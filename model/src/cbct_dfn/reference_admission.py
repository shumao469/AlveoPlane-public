"""Validate a clinician-supplied reference package without reading AI predictions."""
from __future__ import annotations
import csv,hashlib,json,math
from pathlib import Path
from cbct_dfn.audit_stage1 import external_evaluation_admission,FDI

def combine_reference_and_independence(structural_result:dict,identity_gate:dict)->dict:
    """A structurally complete 90-record reference cannot clear scan duplication."""
    reasons=[]
    if structural_result.get('structural_admission_pass') is not True:reasons.append('reference_structural_gate_not_passed')
    if identity_gate.get('G04_release_admitted') is not True:reasons.append('identity_content_release_not_admitted')
    if identity_gate.get('cohort_revision_signed') is not True:reasons.append('revised_eligible_cohort_not_signed')
    return {'formal_external_evaluation_admitted':not reasons,'formal_release_blockers':reasons}

def _file_hash(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(2*1024*1024),b''):h.update(b)
    return h.hexdigest()

def validate_reference_package(receipt_path:str|Path)->dict:
    """Checks structure and recorded attestations; does not authenticate signatures."""
    path=Path(receipt_path).resolve();receipt=json.loads(path.read_text(encoding='utf-8-sig'));errors=[];root=path.parent;files={}
    for role in ['reader_a','reader_b','adjudication','blinding_attestation','clinical_schema_signoff','identity_role_clearance']:
        spec=receipt.get('files',{}).get(role,{})
        if not isinstance(spec,dict) or not spec.get('path') or not spec.get('sha256'):errors.append(role+':missing_file_binding');continue
        p=(root/spec['path']).resolve()
        if not p.is_relative_to(root):errors.append(role+':path_outside_package');continue
        if not p.is_file():errors.append(role+':missing_file');continue
        if _file_hash(p)!=spec['sha256']:errors.append(role+':hash_mismatch');continue
        files[role]=p
    people=receipt.get('reader_roles',{})
    ids=[str(people.get(k,'')).strip() for k in ['reader_a_id','reader_b_id','adjudicator_id']]
    if not all(ids) or len(set(ids))!=3:errors.append('reader_and_adjudicator_roles_not_three_distinct_ids')
    if receipt.get('signatures_verified_by_data_owner') is not True:errors.append('signature_verification_not_attested')
    if receipt.get('unresolved_data_queries')!=0:errors.append('unresolved_data_queries_not_zero')
    expected={(f'G04:{c}',f) for c in range(121,211) for f in FDI}
    for role in ['reader_a','reader_b','adjudication']:
        if role not in files:continue
        with files[role].open(encoding='utf-8-sig',newline='') as f:rows=list(csv.DictReader(f))
        keys=[]
        for i,r in enumerate(rows,2):
            try:key=(r['case_key'],int(r['tooth_fdi']))
            except (KeyError,ValueError):errors.append(f'{role}:row{i}:bad_identity');continue
            keys.append(key);a=r.get('assessable');d=r.get('D_status');ff=r.get('F_status')
            if a=='1':
                if d not in ['0','1'] or ff not in ['0','1']:errors.append(f'{role}:row{i}:known_binary_DF_required')
                if d=='1':
                    try:
                        length=float(r.get('D_length_mm',''))
                        if not math.isfinite(length) or not length>2:errors.append(f'{role}:row{i}:positive_D_length_not_gt2')
                    except (ValueError,TypeError):errors.append(f'{role}:row{i}:positive_D_length_nonnumeric')
                elif d=='0' and r.get('D_length_mm','').strip():
                    try:
                        length=float(r['D_length_mm'])
                        if not math.isfinite(length) or not 0<=length<=2:errors.append(f'{role}:row{i}:negative_D_length_outside_0_to_2')
                    except (ValueError,TypeError):errors.append(f'{role}:row{i}:negative_D_length_nonnumeric')
            elif a=='0':
                if any(r.get(k,'').strip() for k in ['D_status','F_status','D_length_mm']) or not r.get('exclusion_reason','').strip():errors.append(f'{role}:row{i}:invalid_nonassessable_fields')
            else:errors.append(f'{role}:row{i}:assessable_required')
        if len(rows)!=1080 or len(set(keys))!=1080 or set(keys)!=expected:errors.append(role+':coverage_or_duplicate_failure')
    checks=receipt.get('checks',{});ok,missing=external_evaluation_admission(checks)
    errors.extend('prerequisite:'+x for x in missing)
    return {'structural_admission_pass':ok and not errors,'errors':errors,'reference_files_hashed':{k:_file_hash(p) for k,p in files.items()},'AI_predictions_loaded':False,'signature_authenticity_cryptographically_verified':False,'human_attestation_required':True,'performance_evaluation_executed':False}
