"""Train-only fixed-final-epoch core; current protocol permits zero-epoch dispatch only."""
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol
import json,math
from .strict_oof_runtime import UnconfirmedLineage,file_sha,object_sha,contained

class TrainOnlyBackend(Protocol):
    def prepare_train_only(self, *, training_index, training_cases, initializer_artifacts, contract): ...
    def train_epoch(self, epoch: int) -> dict: ...
    def step_scheduler(self, epoch: int) -> None: ...
    def save_final(self, path: Path, *, epoch: int, runtime_contract: dict) -> None: ...

@dataclass(frozen=True)
class TrainContract:
    node_id:str
    final_epoch:int
    training_cases:tuple
    index_relative_path:str
    index_sha256:str
    configuration_sha256:str
    parent_chain_sha256:str

def build_contract(context,root,catalog,node_id):
    node=context.node(node_id)
    if node['kind']!='fit':raise UnconfirmedLineage('Runner dispatches fit nodes only')
    verified=context.verify_catalog(root,catalog,node_id,evidence_mode='synthetic')
    r=json.loads(contained(root,catalog[node_id]['receipt_path']).read_text())
    return TrainContract(node_id,node['epochs'],tuple(node['training_cases']),r['train_index']['path'],
        r['train_index']['sha256'],context.config_digest(node_id),object_sha({n:catalog[n] for n in verified['verified_nodes']}))

def dispatch(context,root,catalog,contract,*,backend=None,execution_mode='zero_epoch',authorization=None,output_root=None):
    # Rebuild from bound evidence instead of trusting a caller-modified dataclass.
    expected=build_contract(context,root,catalog,contract.node_id)
    if expected!=contract:raise UnconfirmedLineage('Train-only contract changed after binding')
    if execution_mode=='zero_epoch':
        # No backend constructor, model/load/loader/epoch/optimizer/checkpoint operation.
        return {'node_id':contract.node_id,'mode':'ZERO_EPOCH_DISPATCH','configured_final_epoch':contract.final_epoch,
            'epochs_executed':0,'training_cases':list(contract.training_cases),'selection_cases':[],
            'training_index_sha256':contract.index_sha256,'parent_chain_sha256':contract.parent_chain_sha256,
            'would_load_weight_parents':context.node(contract.node_id)['weight_parents'],
            'checkpoint_selection':'fixed_final_epoch','checkpoint_written':None,'actual_training_evidence':False,
            'actual_OOF_admitted':False,'backend_calls':0}
    if execution_mode!='train':raise PermissionError('Unsupported execution mode')
    # The frozen Stage14/15 protocol explicitly forbids this branch. No backend call precedes this guard.
    if context.protocol.get('training_authorized') is not True:
        raise PermissionError('Current frozen protocol does not authorize training')
    readiness=context.protocol['readiness']
    required=['new_training_authorization','subject_identity_attestation','signed_detector_anchor_and_target_mask_contract',
        'new_fold_scoped_target_and_ROI_manifests','fixed_epoch_no_heldout_validation_executor']
    if not authorization or not authorization.get('training_authorized') or not all(readiness.get(k) for k in required):
        raise PermissionError('Actual identity/target/executor/training admission remains incomplete')
    # This version has only synthetic contract construction; real adapters/actual catalog admission
    # require a separately frozen integration. Never run a live backend using these fixtures.
    raise PermissionError('Live integration is disabled in Stage15; actual evidence adapters are pending')

def _fixed_final_epoch_core(backend:TrainOnlyBackend,contract:TrainContract,*,training_index,initializer_artifacts,output_root,runtime_contract):
    """Latent loop for future gated integration. Never invoked by the Stage15 dispatcher."""
    out=Path(output_root)/contract.node_id
    if out.exists():raise FileExistsError('Refuse output overwrite')
    out.mkdir(parents=True)
    prepared=backend.prepare_train_only(training_index=training_index,training_cases=contract.training_cases,
        initializer_artifacts=initializer_artifacts,contract=runtime_contract)
    if set(prepared['actual_training_cases'])!=set(contract.training_cases) or prepared.get('selection_cases'):
        raise UnconfirmedLineage('Backend actual patient set violates train-only contract')
    if prepared['loaded_parent_sha256']!=runtime_contract['expected_weight_parent_sha256']:
        raise UnconfirmedLineage('Backend initializer SHA mismatch')
    for path,digest in initializer_artifacts.items():
        if file_sha(path)!=digest:raise UnconfirmedLineage('Initializer changed during load')
    logs=[]
    for epoch in range(1,contract.final_epoch+1):
        stats=backend.train_epoch(epoch)
        if any(k.startswith(('val','test','heldout','best','stop')) for k in stats):
            raise UnconfirmedLineage('Validation or selection feedback is forbidden')
        if any(not math.isfinite(float(v)) for v in stats.values()):raise RuntimeError('Nonfinite training statistic; preserve failure, do not select an earlier model')
        backend.step_scheduler(epoch);logs.append({'epoch':epoch,'training_statistics':stats})
    target=out/'final.pt';backend.save_final(target,epoch=contract.final_epoch,runtime_contract=runtime_contract)
    if not target.is_file():raise RuntimeError('Backend did not write the fixed final checkpoint')
    return {'final_checkpoint':str(target),'sha256':file_sha(target),'epoch':contract.final_epoch,'training_log':logs}
