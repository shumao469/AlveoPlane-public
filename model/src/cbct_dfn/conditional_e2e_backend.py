"""Real conditional E2E train-only backend with explicit no-update pretraining mode."""
from pathlib import Path
import io,json,hashlib,random,time
import numpy as np
import torch
from torch.utils.data import Dataset,DataLoader
from .models import LPPlaneModel,DFMPRModel
from .advanced_models import LPDFEndToEndModel,MPRSpec
from .strict_backend_masks import strict_e2e_loss
from .strict_oof_runtime import file_sha,UnconfirmedLineage
from .cache_receipt_contract import digest,require
from .poststep4 import teacher_longitudinal_fallback

def tensor_state_sha(state):
    h=hashlib.sha256()
    for name,t in sorted(state.items()):
        a=t.detach().cpu().contiguous().numpy();h.update(name.encode());h.update(str(a.dtype).encode());h.update(str(a.shape).encode());h.update(a.tobytes())
    return h.hexdigest()

def teacher_kwargs(batch,epoch):
    alpha=max(0.,min(1.,(epoch-5)/25))
    if alpha>=1.:return {'teacher_forcing':1.}
    endpoints,valid=teacher_longitudinal_fallback(batch)
    return {'teacher_normal':batch['p_normal_lps'],'teacher_offset_mm':batch['p_offset_mm'],
        'teacher_l_endpoints_norm':endpoints,'teacher_l_mask':valid,'teacher_forcing':alpha}

class VerifiedConditionalDataset(Dataset):
    def __init__(self,store,rows,*,fold,augment=False):
        self.store=store;self.rows=rows;self.augment=augment
        require(rows==store.training_rows(fold),'Dataset must use exact own-training rows')
    def __len__(self):return len(self.rows)
    def __getitem__(self,index):
        row=self.rows[index];payload=self.store.load(row)
        keys=['image','l_endpoints_norm','l_mask','p_normal_lps','p_offset_mm','p_mask','d_endpoints_norm','f_endpoints_norm',
            'd_endpoint_mask','f_endpoint_mask','d_positive','f_positive','d_length_mm','f_length_mm','roi_half_extent_mm_xyz','roi_center_lps_mm','pixel_spacing_xy_mm']
        sample={k:torch.as_tensor(payload[k].copy(),dtype=torch.float32) for k in keys}
        if self.augment:
            image=sample['image'];image=(image*np.random.uniform(.9,1.1)+np.random.uniform(-.05,.05)).clamp(0,1)
            if np.random.rand()<.3:image=image+torch.randn_like(image)*.01
            sample['image']=image
        sample.update(case_id=row['case_id'],tooth_fdi=int(row['tooth_fdi']),copy_index=int(row['copy_index']),
            sample_eligible=torch.tensor(1.),d_known_mask=torch.tensor(float(row['d_known_mask'])),f_known_mask=torch.tensor(float(row['f_known_mask'])))
        return sample

class ConditionalE2EBackend:
    def __init__(self,store,*,fold,protocol_path,protocol_sha256,device,execution_mode='zero_update'):
        require(file_sha(protocol_path)==protocol_sha256,'Conditional protocol SHA mismatch')
        self.protocol=json.loads(Path(protocol_path).read_text());self.protocol_path=Path(protocol_path);self.protocol_sha256=protocol_sha256
        self.store=store;self.fold=fold;self.device=torch.device(device);self.execution_mode=execution_mode
        require(execution_mode in ['zero_update','train'],'Invalid execution mode')
        self.optimizer_steps=0;self.scheduler_steps=0;self.completed_epochs=0;self.prepared=False
    def _assert_training(self):
        if self.execution_mode!='train' or self.protocol['permissions'].get('formal_training') is not True:
            raise PermissionError('Formal training is not authorized by the frozen conditional protocol')
        require(file_sha(self.protocol_path)==self.protocol_sha256,'Protocol changed before optimization')
        self.store.verify_source_locks()
    def prepare_train_only(self,*,training_index,training_cases,initializer_artifacts,contract):
        require(not self.prepared,'Backend preparation cannot silently restart')
        self.store.verify_source_locks();rows=self.store.validate_train_index(training_index,self.fold)
        actual=sorted({r['case_id'] for r in rows});require(actual==sorted(training_cases),'Own-training patient set mismatch')
        require(not initializer_artifacts and contract.get('initialization')=='random','Conditional route rejects inherited/resume weights')
        require(contract.get('fold')==self.fold and contract.get('manifest_sha256')==self.store.manifest_sha256,'Wrong fold/manifest contract')
        seed=20260719+self.fold;random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
        if self.device.type=='cuda':torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
        self.model=LPDFEndToEndModel(LPPlaneModel(base=24,embedding_dim=256,max_offset_mm=12.),DFMPRModel(base=32),MPRSpec()).to(self.device)
        self.optimizer=torch.optim.AdamW(self.model.parameters(),lr=5e-5,weight_decay=1e-5)
        self.scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(self.optimizer,T_max=80)
        self.generator=torch.Generator().manual_seed(seed)
        self.dataset=VerifiedConditionalDataset(self.store,rows,fold=self.fold,augment=self.execution_mode=='train')
        self.loader=DataLoader(self.dataset,batch_size=2,shuffle=True,num_workers=0,generator=self.generator)
        self.prepared=True
        return {'actual_training_cases':actual,'selection_cases':[],'loaded_parent_sha256':{},'random_seed':seed,'samples':len(rows),
            'heldout_loader_constructed':False,'model_parameters':sum(p.numel() for p in self.model.parameters())}
    def _batch(self,batch):return {k:v.to(self.device) if torch.is_tensor(v) else v for k,v in batch.items()}
    def _loss(self,batch,epoch):
        outputs=self.model(batch['image'],batch['roi_half_extent_mm_xyz'],**teacher_kwargs(batch,epoch))
        loss,parts=strict_e2e_loss(outputs,batch,output_hw=(192,128),pixel_spacing_xy_mm=(.15,.15),sigma_px=2.)
        require(bool(torch.isfinite(loss)),'Nonfinite actual conditional loss')
        return loss,parts
    def zero_update_selfcheck(self):
        require(self.prepared and self.execution_mode=='zero_update','Zero-update mode required')
        params_before=tensor_state_sha(self.model.state_dict());scheduler_before=digest(self.scheduler.state_dict())
        require(not self.optimizer.state,'Optimizer must be pristine before selfcheck')
        original_step=self.optimizer.step;scheduler_class=type(self.scheduler);original_scheduler_step=scheduler_class.step
        def no_step(*a,**k):raise PermissionError('Optimizer/scheduler step tripwire: zero-update only')
        self.optimizer.step=no_step;scheduler_class.step=no_step
        records=[];started=time.monotonic()
        try:
            # Fixed first two own-training rows, no augmentation or heldout selection.
            loader=DataLoader(self.dataset,batch_size=2,shuffle=False,num_workers=0);batch=self._batch(next(iter(loader)))
            require(all(self.store.casefold[c]!=self.fold for c in batch['case_id']),'Heldout selfcheck access')
            self.model.train()
            for epoch in [1,80]:
                self.optimizer.zero_grad(set_to_none=True)
                for p in self.model.df_model.parameters():p.requires_grad_(epoch>3)
                loss,parts=self._loss(batch,epoch);loss.backward()
                grads=[p.grad for p in self.model.parameters() if p.grad is not None]
                require(grads and all(bool(torch.isfinite(g).all()) for g in grads),'Missing/nonfinite gradients in actual backend')
                norm=torch.sqrt(sum((g.detach().float().square().sum() for g in grads)))
                require(bool(norm>0),'All model gradients zero')
                records.append({'check_epoch':epoch,'training_batch_loss_not_performance':float(loss.detach()),'gradient_L2':float(norm),
                    'finite_gradient_tensors':len(grads),'teacher_inputs_present':epoch==1,'optimizer_steps':0,'scheduler_steps':0})
            self.optimizer.zero_grad(set_to_none=True)
            after=tensor_state_sha(self.model.state_dict());require(after==params_before,'Model parameter/buffer update during zero-update check')
            require(not self.optimizer.state and digest(self.scheduler.state_dict())==scheduler_before,'Optimizer/scheduler changed during selfcheck')
            # Self-generated state only, never baseline checkpoints. Strict roundtrip in memory.
            stream=io.BytesIO();torch.save({'model':self.model.state_dict(),'optimizer':self.optimizer.state_dict(),'scheduler':self.scheduler.state_dict(),
                'epoch':0,'evidence_kind':'ZERO_UPDATE_INITIAL_STATE_NOT_TRAINED'},stream);stream.seek(0)
            recovered=torch.load(stream,map_location=self.device,weights_only=True);self.model.load_state_dict(recovered['model'],strict=True)
            self.optimizer.load_state_dict(recovered['optimizer']);self.scheduler.load_state_dict(recovered['scheduler'])
            require(tensor_state_sha(self.model.state_dict())==params_before and not self.optimizer.state and digest(self.scheduler.state_dict())==scheduler_before,'Strict state roundtrip changed state')
            return {'fold':self.fold,'samples_loaded':2,'sample_identities':list(zip(batch['case_id'],batch['tooth_fdi'].cpu().tolist(),batch['copy_index'].cpu().tolist())),
                'checks':records,'parameter_and_buffer_sha256_before':params_before,'parameter_and_buffer_sha256_after':after,'optimizer_state_entries':0,
                'optimizer_steps':self.optimizer_steps,'scheduler_steps':self.scheduler_steps,'scheduler_state_unchanged':True,
                'strict_model_optimizer_scheduler_memory_roundtrip':True,'trained_checkpoint_written':False,'heldout_or_G04_access':False,
                'training_epochs_executed':0,'seconds':round(time.monotonic()-started,2)}
        finally:
            self.optimizer.step=original_step;scheduler_class.step=original_scheduler_step;self.optimizer.zero_grad(set_to_none=True)
    def train_epoch(self,epoch):
        self._assert_training();require(self.prepared and epoch==self.completed_epochs+1 and 1<=epoch<=80,'Invalid fixed epoch sequence')
        self.model.train();values=[]
        for p in self.model.df_model.parameters():p.requires_grad_(epoch>3)
        for raw in self.loader:
            batch=self._batch(raw);self.optimizer.zero_grad(set_to_none=True);loss,_=self._loss(batch,epoch);loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(),5.,error_if_nonfinite=True);self.optimizer.step();self.optimizer_steps+=1;values.append(float(loss.detach()))
        self.completed_epochs=epoch
        return {'loss':float(np.mean(values)),'optimizer_steps':self.optimizer_steps}
    def step_scheduler(self,epoch):
        self._assert_training();require(epoch==self.completed_epochs and self.scheduler_steps==epoch-1,'Scheduler epoch mismatch')
        self.scheduler.step();self.scheduler_steps+=1
    def save_final(self,path,*,epoch,runtime_contract):
        self._assert_training();require(epoch==self.completed_epochs==self.scheduler_steps==80,'Only fixed final epoch may be saved')
        path=Path(path);require(path.name=='final.pt','No best/early selected checkpoints')
        with path.open('xb') as f:torch.save({'model':self.model.state_dict(),'optimizer':self.optimizer.state_dict(),'scheduler':self.scheduler.state_dict(),
            'epoch':epoch,'conditional_contract':runtime_contract,'protocol_sha256':self.protocol_sha256},f)

def dispatch_conditional_training(backend,contract,*,training_index,output_root,runtime_contract,authorization=None):
    """Real fixed-final loop integration, guarded before any training output is made."""
    backend._assert_training()
    if not authorization or authorization.get('formal_training') is not True:raise PermissionError('Explicit new training authorization required')
    require(contract.final_epoch==80 and contract.node_id==f'conditional_E2E_outer{backend.fold}','Wrong conditional fixed-final contract')
    require(runtime_contract.get('expected_weight_parent_sha256')=={} and runtime_contract.get('initialization')=='random','No inherited conditional parents')
    from .strict_train_only_runner import _fixed_final_epoch_core
    return _fixed_final_epoch_core(backend,contract,training_index=training_index,initializer_artifacts={},output_root=output_root,runtime_contract=runtime_contract)
