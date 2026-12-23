"""Hash-bound runtime contracts. Synthetic fixtures never certify real OOF."""
from pathlib import Path
from copy import deepcopy
import csv,hashlib,json

class UnconfirmedLineage(ValueError):
    pass

def file_sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(4<<20),b''):h.update(block)
    return h.hexdigest()

def object_sha(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':')).encode()).hexdigest()

def contained(root,relative):
    root=Path(root).resolve();p=Path(relative)
    if p.is_absolute() or '..' in p.parts:raise UnconfirmedLineage('Unsafe artifact path')
    target=(root/p).resolve()
    if not target.is_relative_to(root):raise UnconfirmedLineage('Artifact escaped catalog root')
    return target

class StrictOOFContext:
    def __init__(self,*,plan_path,plan_sha256,protocol_path,protocol_sha256,manifest_sha256,source_locks):
        self.plan_path=Path(plan_path);self.protocol_path=Path(protocol_path)
        self.plan_hash=plan_sha256;self.protocol_hash=protocol_sha256
        self.manifest_hash=manifest_sha256;self.source_locks=dict(source_locks)
        self.check_locks()
        self.plan=json.loads(self.plan_path.read_text());self.protocol=json.loads(self.protocol_path.read_text())
        if self.plan['protocol_sha256']!=self.protocol_hash or self.protocol['manifest_sha256']!=self.manifest_hash:
            raise UnconfirmedLineage('Frozen plan/protocol/manifest binding mismatch')
        self.nodes={n['node_id']:n for n in self.plan['nodes']}
        self.casefold=dict(self.plan['case_fold']);self.eligible=set(self.plan['eligible_tooth_keys'])
        if len(self.casefold)!=33 or len(self.eligible)!=391 or 'G01_001:32' in self.eligible:
            raise UnconfirmedLineage('Frozen 33/391 population mismatch')
        self.source_digest=object_sha(self.source_locks)
        self.memory_digest=object_sha({'plan':self.plan,'nodes':self.nodes})

    def check_locks(self):
        if hasattr(self,'memory_digest') and object_sha({'plan':self.plan,'nodes':self.nodes})!=self.memory_digest:
            raise UnconfirmedLineage('In-memory frozen plan changed')
        if file_sha(self.plan_path)!=self.plan_hash or file_sha(self.protocol_path)!=self.protocol_hash:
            raise UnconfirmedLineage('Frozen plan/protocol bytes changed')
        if not self.source_locks:raise UnconfirmedLineage('Missing source binding')
        for path,digest in self.source_locks.items():
            if file_sha(path)!=digest:raise UnconfirmedLineage('Bound source changed: '+path)

    def node(self,node_id):
        if node_id not in self.nodes:raise UnconfirmedLineage('Unknown/unverified ancestor node')
        return deepcopy(self.nodes[node_id])

    def config_digest(self,node_id):
        return object_sha({'node':self.node(node_id),'design':self.protocol['single_design'],
            'recipe_inputs':self.protocol['frozen_input_files']})

    def train_index(self,path,node_id):
        n=self.node(node_id)
        if n['kind']!='fit':raise UnconfirmedLineage('Only fit nodes accept a training index')
        with Path(path).open(encoding='utf-8-sig') as f:rows=list(csv.DictReader(f))
        cases={r['case_id'] for r in rows}
        if cases!=set(n['training_cases']) or any(not c.startswith('G01_') for c in cases):
            raise UnconfirmedLineage('Training index contains heldout/quarantined or missing cases')
        if any(r.get('role','train')!='train' or float(r.get('supervision_mask',1))!=1 for r in rows):
            raise UnconfirmedLineage('Training index role/mask mismatch')
        triples=[(r['case_id'],int(r['tooth_fdi']),int(r['copy_index'])) for r in rows]
        expected={(key.split(':')[0],int(key.split(':')[1]),copy) for key in n['allowed_training_tooth_keys'] for copy in (0,1)}
        if len(triples)!=len(set(triples)) or set(triples)!=expected:
            raise UnconfirmedLineage('Unknown/disputed, duplicate or missing training tooth/copy')
        return {'sha256':file_sha(path),'training_cases':sorted(cases),'rows':len(rows),
            'tooth_keys_digest':object_sha(sorted(n['allowed_training_tooth_keys']))}

    def verify_catalog(self,root,catalog,node_id,*,evidence_mode='synthetic'):
        self.check_locks();root=Path(root);active=set();cache={}
        if evidence_mode not in {'synthetic','actual'}:raise UnconfirmedLineage('Unknown evidence mode')
        def visit(nid):
            if nid in active:raise UnconfirmedLineage('Cyclic receipt ancestry')
            if nid in cache:return cache[nid]
            n=self.node(nid)
            if nid not in catalog:raise UnconfirmedLineage('Missing ancestor evidence: '+nid)
            entry=catalog[nid]
            if any(key not in entry for key in ['artifact_path','receipt_path','artifact_sha256','receipt_sha256']):
                raise UnconfirmedLineage('Missing ancestor artifact/receipt binding')
            artifact=contained(root,entry['artifact_path']);receiptpath=contained(root,entry['receipt_path'])
            if not artifact.is_file() or not receiptpath.is_file():raise UnconfirmedLineage('Missing ancestor artifact/receipt file')
            if file_sha(artifact)!=entry['artifact_sha256']:raise UnconfirmedLineage('Parent artifact SHA mismatch: '+nid)
            if file_sha(receiptpath)!=entry['receipt_sha256']:raise UnconfirmedLineage('Parent receipt SHA mismatch: '+nid)
            r=json.loads(receiptpath.read_text())
            synthetic=r.get('evidence_kind')=='SYNTHETIC_ZERO_EPOCH'
            if evidence_mode=='actual' and synthetic:raise UnconfirmedLineage('Synthetic evidence cannot become actual OOF')
            if evidence_mode=='synthetic' and not synthetic:raise UnconfirmedLineage('Unbound historical/actual evidence is not a synthetic fixture')
            if evidence_mode=='actual':
                if r.get('evidence_kind')!='ACTUAL_COMPLETED_RUN':raise UnconfirmedLineage('Missing actual completed-run evidence')
                required=['identity_attestation_sha256','target_admission_sha256','backend_source_sha256','actual_input_binding_sha256']
                if any(not r.get(k) for k in required):raise UnconfirmedLineage('Actual admission evidence is missing')
            expected={'node_id':nid,'plan_sha256':self.plan_hash,'protocol_sha256':self.protocol_hash,
                'source_lock_sha256':self.source_digest,'configuration_sha256':self.config_digest(nid),
                'manifest_sha256':self.manifest_hash,'artifact_sha256':entry['artifact_sha256'],
                'training_cases':n.get('training_cases',[]),'selection_cases':n.get('selection_cases',[]),
                'prediction_cases':n.get('prediction_cases',[]),'outer_fold':n.get('outer_fold'),
                'final_epoch_planned':n.get('epochs'),'seed':n.get('seed')}
            for key,value in expected.items():
                if r.get(key)!=value:raise UnconfirmedLineage('Runtime field binding mismatch: '+nid+'/'+key)
            if r.get('selection_cases'):raise UnconfirmedLineage('Patient exposure through model selection')
            if synthetic and r.get('epochs_executed')!=0:raise UnconfirmedLineage('Synthetic receipts must execute zero epochs')
            if evidence_mode=='actual' and n['kind']=='fit' and r.get('epochs_executed')!=n['epochs']:
                raise UnconfirmedLineage('Actual checkpoint is not the fixed terminal epoch')
            expectedparents={parent:{'node_id':parent,'artifact_sha256':catalog[parent]['artifact_sha256'],
                'receipt_sha256':catalog[parent]['receipt_sha256']} for parent in n['parents'] if parent in catalog}
            if len(expectedparents)!=len(n['parents']):raise UnconfirmedLineage('Missing ancestor catalog entry')
            refs=r.get('parents',[])
            if len(refs)!=len(expectedparents) or {x['node_id']:x for x in refs}!=expectedparents:
                raise UnconfirmedLineage('Parent SHA/receipt chain does not match every frozen dependency')
            if n['kind']=='fit':
                idx=r.get('train_index')
                if not idx:raise UnconfirmedLineage('Missing actual training-index binding')
                info=self.train_index(contained(root,idx['path']),nid)
                if info['sha256']!=idx['sha256']:raise UnconfirmedLineage('Training manifest SHA mismatch')
                if r.get('checkpoint_selection')!='fixed_final_epoch':raise UnconfirmedLineage('Validation best checkpoint not permitted')
                if r.get('initialization')!=n['initialization'] or r.get('weight_parents')!=n['weight_parents']:
                    raise UnconfirmedLineage('Initializer/resume ancestry is unconfirmed')
                if r.get('resume_checkpoint') is not None:raise UnconfirmedLineage('Resume is not admitted')
            active.add(nid);exposure=set(r.get('training_cases',[]))
            for parent in n['parents']:
                state=visit(parent);exposure.update(state['exposure'])
                if n['kind']!='lock' and self.nodes[parent].get('outer_fold')!=n.get('outer_fold'):
                    raise UnconfirmedLineage('Cross-outer-fold ancestor')
            active.remove(nid)
            if n['kind']=='predict' and set(r['prediction_cases'])&exposure:
                raise UnconfirmedLineage('Transitive same-patient exposure in prediction')
            if n['kind']=='predict' and r.get('deployment_inputs')!=n['deployment_inputs']:
                raise UnconfirmedLineage('Manual L/P or other undeclared deployment input')
            if n['kind']=='fit':
                held={c for c,f in self.casefold.items() if f==n['outer_fold']}
                if held&exposure:raise UnconfirmedLineage('Outer heldout in transitive fit ancestry')
            cache[nid]={'exposure':exposure,'receipt':r};return cache[nid]
        result=visit(node_id)
        return {'node_id':node_id,'verified_nodes':sorted(cache),'exposure_cases':sorted(result['exposure']),
            'evidence_mode':evidence_mode,'actual_OOF_admitted':False,
            'status':'SYNTHETIC_CHAIN_VALIDATED_ONLY' if evidence_mode=='synthetic' else 'ACTUAL_CHAIN_HASHES_CHECKED_NOT_CLINICAL_ADMISSION'}
