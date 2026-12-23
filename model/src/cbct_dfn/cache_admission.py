"""Exact per-node manifest admission; no cache loader, generation or training."""
from .cache_receipt_contract import require,validate_receipt

def expected_identities(node):
    component=node['component'];cases=node['training_cases']
    tooths=sorted((key.split(':')[0],int(key.split(':')[1])) for key in node['allowed_training_tooth_keys'])
    require(len(set(tooths))==len(tooths) and all(c in cases for c,t in tooths),'Invalid frozen tooth-key subset')
    if component=='detector':return [[c,None,None,'detector'] for c in sorted(cases)]
    if component=='DF':return [[c,t,None,'DF'] for c,t in tooths]
    families=['LP','DF'] if component=='joint' else ['LP'] if component=='LP' else ['E2E']
    return [[c,t,i,f] for f in families for c,t in tooths for i in ([None] if f=='DF' else [0,1])]

def validate_manifest(node,rows,catalog,trusted,bindings,*,mode='synthetic',actual_executions=frozenset()):
    expected={tuple(x) for x in expected_identities(node)}
    keys=[tuple(r['identity']) for r in rows]
    require(len(keys)==len(set(keys)) and set(keys)==expected,'Missing/duplicate/foreign own-training manifest entry')
    results=[]
    for row in rows:
        identity=row['identity'];key=tuple(identity);family=identity[3]
        require(row.get('node_id')==node['node_id'],'Foreign node manifest')
        require(row.get('role')=='train','Manifest admits validation/selection row')
        require(row.get('label_source_sha256')==bindings['label_source_sha256'],'Unbound label source')
        if family!='detector':
            require(row.get('eligible')==1 and row.get('d_known_mask')==row.get('f_known_mask')==1,'Unknown/excluded task admitted or known negative dropped')
            for task in ['d','f']:
                m=row.get(task+'_endpoint_mask');visible=row.get(task+'_geometry_visible')
                require(m in [0,1] and type(visible) is bool,'Invalid geometry mask')
                require(not m or visible,'Out-of-window endpoint geometry supervision')
        else:
            masks=row.get('detector_masks',{});known=masks.get('annotation_known',[]);inside=masks.get('center_inside',[]);effective=masks.get('effective',[])
            require(len(known)==len(inside)==len(effective)==12,'Detector requires12slot QC')
            require(known==bindings['detector_known'][identity[0]] and inside==bindings['detector_inside'][identity[0]],'Detector mask differs from frozen eligibility/bounds')
            require(all(k in [0,1] and i in [0,1] and e==k*i for k,i,e in zip(known,inside,effective)),'Invalid effective detector mask')
        exp={'identity':identity,'node_id':node['node_id'],'cache_sha256':row['cache_sha256'],'volume_sha256':bindings['volumes'][identity[0]],
            **bindings['family_bindings'][family]}
        results.append(validate_receipt(row['receipt_sha256'],catalog,trusted,exp,mode=mode,actual_executions=actual_executions))
    if node['component']=='joint':
        # Exact flattened LP/DF keys guarantee both LP copies point to one same-tooth DF.
        require(all((c,t,None,'DF') in expected for c,t,i,f in keys if f=='LP'),'Joint LP/DF tooth correspondence mismatch')
    return {'node_id':node['node_id'],'contract_pass':True,'rows':len(rows),'evidence_mode':mode,
        'synthetic_validation_only':mode=='synthetic','actual_cache_gate_pass':mode=='actual' and all(r['actual_cache_gate_pass'] for r in results),
        'actual_training_admitted':False,'actual_inference_admitted':False,'scoring_denominator':391,
        'OOF_and_clinical_gates_satisfied':False}

def evaluate_manifest(*args,**kwargs):
    from .strict_oof_runtime import UnconfirmedLineage
    try:return validate_manifest(*args,**kwargs)
    except (UnconfirmedLineage,KeyError,TypeError,ValueError) as exc:
        return {'contract_pass':False,'reason':str(exc),'actual_cache_gate_pass':False,'actual_training_admitted':False,'actual_inference_admitted':False,'scoring_denominator':391}
