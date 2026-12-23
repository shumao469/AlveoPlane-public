"""Six metadata preparation adapters; real model/epoch methods fail closed."""
from pathlib import Path
import csv
from .strict_oof_runtime import UnconfirmedLineage,file_sha,contained,object_sha
from .strict_train_only_runner import build_contract,dispatch

SPECS={
 'detector':{'model':'ToothDetector3D','loss':'detector_v2_loss','input':'whole_CBCT','scope':[],'mask_fields':['center_annotation_known_mask'],'epochs':120},
 'LP':{'model':'LPPlaneModel','loss':'lp_loss','input':'3D_ROI','scope':[],'mask_fields':['l_mask','p_mask'],'epochs':180},
 'DF':{'model':'DFMPRModel','loss':'df_loss','input':'3_channel_MPR','scope':[],'mask_fields':['d_known_mask','f_known_mask','d_endpoint_mask','f_endpoint_mask'],'epochs':180},
 'joint':{'model':'TeacherForcedLPDFModel','loss':'teacher_forced_joint_loss','input':'3D_ROI_and_train_teacher_P','scope':['lp_model','df_model'],'mask_fields':['l_mask','p_mask','d_known_mask','f_known_mask','d_endpoint_mask','f_endpoint_mask'],'epochs':40},
 'E2E':{'model':'LPDFEndToEndModel','loss':'e2e_joint_loss','input':'3D_ROI_and_differentiable_MPR','scope':['whole_model'],'mask_fields':['l_mask','p_mask','d_known_mask','f_known_mask','d_endpoint_mask','f_endpoint_mask'],'epochs':80},
 'refined':{'model':'LPDFEndToEndModel','loss':'refined_pair_loss','input':'paired_3D_ROI_c0_c1','scope':['whole_model'],'mask_fields':['l_mask','p_mask','d_known_mask','f_known_mask','d_endpoint_mask','f_endpoint_mask'],'epochs':30},
}

class MockModelOnlyLoader:
    """Reads/hash-checks synthetic fixture bytes only, never torch.load or a model."""
    def __init__(self):self.calls=[]
    def load(self,path,*,parent_node,scope,strict,load_optimizer,load_scheduler):
        p=Path(path)
        if p.suffix!='.fixture' or 'SYNTHETIC' not in p.name:raise UnconfirmedLineage('Mock loader refuses real checkpoint')
        if not strict or load_optimizer or load_scheduler:raise UnconfirmedLineage('Initializer must be strict model-only')
        result={'parent_node':parent_node,'scope':scope,'sha256_read':file_sha(p),'strict':strict,
            'optimizer_loaded':False,'scheduler_loaded':False,'evidence_kind':'MOCK_FIXTURE_LOAD_ONLY'}
        self.calls.append(result.copy());return result

class ComponentAdapter:
    component=None
    def prepare_zero_epoch(self,context,root,catalog,supervision,node_id,*,loader,training_manifest=None):
        n=context.node(node_id);spec=SPECS[self.component]
        if n['kind']!='fit' or n['component']!=self.component or n['epochs']!=spec['epochs']:
            raise UnconfirmedLineage('Component or fixed budget mismatch')
        contract=build_contract(context,root,catalog,node_id)
        slots=supervision.slots(node_id);mask_result=supervision.validate_slots(node_id,slots)
        if training_manifest is None:training_rows=supervision.training_rows(node_id)
        else:
            with Path(training_manifest).open(encoding='utf-8-sig') as f:training_rows=list(csv.DictReader(f))
            context.train_index(training_manifest,node_id)
        train_result=supervision.validate_training_rows(node_id,training_rows)
        parents=n['weight_parents']
        if len(parents)!=len(spec['scope']):raise UnconfirmedLineage('Initializer architecture/parent count mismatch')
        load_receipts=[]
        for parent,scope in zip(parents,spec['scope']):
            record=catalog[parent];path=contained(root,record['artifact_path']);expected=record['artifact_sha256']
            if file_sha(path)!=expected:raise UnconfirmedLineage('Initializer SHA before load mismatch')
            result=loader.load(path,parent_node=parent,scope=scope,strict=True,load_optimizer=False,load_scheduler=False)
            if file_sha(path)!=expected or result.get('sha256_read')!=expected:raise UnconfirmedLineage('Initializer SHA during/after load mismatch')
            if result.get('parent_node')!=parent or result.get('scope')!=scope or result.get('strict') is not True or result.get('optimizer_loaded') or result.get('scheduler_loaded'):
                raise UnconfirmedLineage('Initializer submodel/strict/model-only handshake mismatch')
            load_receipts.append(result)
        # Rehash all parents after the callback, not only direct weight parents.
        context.verify_catalog(root,catalog,node_id,evidence_mode='synthetic')
        dispatched=dispatch(context,root,catalog,contract,execution_mode='zero_epoch')
        return {**dispatched,'adapter':type(self).__name__,'component':self.component,'specification':spec,
            'supervision_validation':mask_result,'mock_initializer_loads':load_receipts,
            'actual_metadata_train_subset':train_result,'training_manifest_sha256':file_sha(training_manifest) if training_manifest else None,
            'hardcase_weights':'uniform_1','validation_loader_constructed':False,'model_constructed':False,
            'real_checkpoint_loaded':False,'loss_executed':False,'actual_auto_ROI_ready':False,
            'live_component_backend_ready':False,'actual_OOF_admitted':False}

    def prepare_train_only(self,**kwargs):raise PermissionError('Live adapter unavailable: require actual autoROI/target/identity contracts and training authorization')
    def train_epoch(self,*args,**kwargs):raise PermissionError('No training authorized')
    def step_scheduler(self,*args,**kwargs):raise PermissionError('No optimization authorized')
    def save_final(self,*args,**kwargs):raise PermissionError('No real checkpoint authorized')

class DetectorAdapter(ComponentAdapter):component='detector'
class LPAdapter(ComponentAdapter):component='LP'
class DFAdapter(ComponentAdapter):component='DF'
class JointAdapter(ComponentAdapter):component='joint'
class E2EAdapter(ComponentAdapter):component='E2E'
class RefinedAdapter(ComponentAdapter):component='refined'
ADAPTERS={c:cls for c,cls in zip(SPECS,[DetectorAdapter,LPAdapter,DFAdapter,JointAdapter,E2EAdapter,RefinedAdapter])}
