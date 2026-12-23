"""Pre-generation receipt contracts. Successful synthetic checks never admit real data."""
import hashlib,json,math
from .strict_oof_runtime import UnconfirmedLineage

def digest(value):return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
def require(ok,message):
    if not ok:raise UnconfirmedLineage(message)
def valid_sha(value):return isinstance(value,str) and len(value)==64 and all(c in '0123456789abcdef' for c in value)

def origin_status(record,copy_fact,*,recorded_transform_bound=False):
    """Interpret frozen provenance actions; never use case ID to infer staleness."""
    require(copy_fact['current_cache_sha256']==record['sample_sha256'] and copy_fact['source_cache_sha256']==record['source_sha256'],'Provenance SHA does not match inspected bytes')
    action=record.get('action',record.get('recorded_action'))
    if action=='byte_exact_local_copy':
        require(copy_fact['byte_equal'] and record['source_sha256']==record['sample_sha256'],'Byte-copy action contradicts content hashes')
        origin='BYTE_EXACT_COPY';pixel='SHA_ONLY'
    elif action=='corrected_CT_resampling_same_physical_ROI_and_targets':
        origin='RECORDED_TRANSFORM';pixel='TRANSFORM_METADATA_BOUND' if recorded_transform_bound else 'SHA_ONLY'
    else:origin='UNKNOWN';pixel='SHA_ONLY'
    return {'origin':origin,'pixel_evidence':pixel,'actual_pixel_replay_verified':False,'stale_proven':False,
        'actual_OOF_verified':False,'clinical_admission':False}

def validate_receipt(key,catalog,trusted,expected,*,mode='synthetic',actual_executions=frozenset(),_stack=()):
    require(mode in ['synthetic','actual'],'Invalid evidence mode')
    require(key in trusted and key in catalog,'Receipt absent from frozen trusted catalog')
    require(key not in _stack,'Receipt ancestry cycle')
    r=catalog[key];require(digest(r)==key,'Receipt digest mismatch')
    kind=r.get('evidence_kind');require(kind in ['SYNTHETIC_TEST_ONLY','ACTUAL_DOCUMENTED'],'Unrecognized evidence kind')
    require(mode!='actual' or kind=='ACTUAL_DOCUMENTED','Synthetic receipt cannot admit actual cache')
    for name in ['identity','node_id','volume_sha256','geometry_sha256','producer_sha256','config_sha256']:
        require(name in expected and expected[name] is not None and r.get(name)==expected[name],'Receipt binding mismatch: '+name)
    for name in ['volume_sha256','geometry_sha256','producer_sha256','config_sha256','cache_sha256','source_artifact_sha256']:
        require(valid_sha(r.get(name)),'Missing/invalid SHA: '+name)
    require(r.get('determinism') in ['deterministic','fixed_seed'],'Unbound determinism policy')
    if r['determinism']=='fixed_seed':require(type(r.get('seed')) is int,'Missing fixed seed')
    identity=r['identity'];require(len(identity)==4 and identity[0].startswith('G01_'),'Foreign cohort in receipt')
    origin=r.get('origin');require(origin in ['BYTE_EXACT_COPY','RECORDED_TRANSFORM'],'Unknown origin cannot qualify')
    if origin=='BYTE_EXACT_COPY':
        require(r['source_artifact_sha256']==r['cache_sha256'],'Byte-copy SHA inequality')
        parent=r.get('parent_receipt_sha256');require(parent in trusted and parent in catalog,'Byte-copy source has no trusted pixel ancestry')
        require(catalog[parent].get('cache_sha256')==r['source_artifact_sha256'],'Copy parent artifact mismatch')
        parent_result=validate_receipt(parent,catalog,trusted,expected,mode=mode,actual_executions=actual_executions,_stack=_stack+(key,))
        require(parent_result['pixel_evidence']=='PIXEL_REPLAY_VERIFIED','Copy ancestor lacks full pixel replay')
    else:
        witness_key=r.get('pixel_witness_sha256');require(witness_key in trusted and witness_key in catalog,'Recorded transform is not pixel replay: missing trusted witness')
        w=catalog[witness_key];require(digest(w)==witness_key,'Pixel witness digest mismatch')
        require(w.get('evidence_kind')==kind,'Mixed synthetic and actual witness')
        for name in ['identity','node_id','volume_sha256','geometry_sha256','producer_sha256','config_sha256','cache_sha256']:
            require(w.get(name)==r[name],'Pixel witness binding mismatch: '+name)
        require(w.get('method')=='FULL_ARRAY_CANONICAL_REPLAY' and w.get('result')=='PASS','Sample/header/SHA-only checks cannot replace full replay')
        shape=w.get('shape',[]);family=identity[3];expected_shape=expected['image_shape']
        require(shape==expected_shape and all(type(n) is int and n>0 for n in shape),'Pixel replay shape mismatch')
        require(w.get('dtype')=='float32' and w.get('axis_order')==('SHW' if family=='DF' else 'CZYX'),'Pixel replay dtype/axis mismatch')
        require(w.get('inspected_voxels')==math.prod(shape),'Partial pixel replay coverage')
        require(valid_sha(w.get('expected_pixel_sha256')) and w['expected_pixel_sha256']==w.get('observed_pixel_sha256'),'Pixel replay content mismatch')
        if mode=='actual':require(witness_key in actual_executions,'No frozen actual replay execution record')
    require(r['cache_sha256']==expected['cache_sha256'],'Manifest/cache artifact SHA mismatch')
    return {'origin':origin,'pixel_evidence':'PIXEL_REPLAY_VERIFIED','synthetic_contract_pass':mode=='synthetic',
        'actual_cache_gate_pass':mode=='actual','training_admitted':False,'clinical_admission':False}
