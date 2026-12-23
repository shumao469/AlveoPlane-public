"""Non-admitting QC for G01 draft anatomical-reference submissions.

This module never changes legacy labels, launches inference, or authenticates a
physician signature. All model/external reference release remains false.
"""
from __future__ import annotations
import hashlib,json,re
from pathlib import Path
import numpy as np
import pandas as pd
CORE=('CEJ_B','CEJ_L','INCISAL_OR_CUSP','ROOT_APEX')
STATES={'pending','defined','not_visible','not_assessable'}

def read_slicer_fiducials(path):
    """Normalize explicitly identified RAS/LPS millimetres; undefined stays null."""
    data=json.loads(Path(path).read_text(encoding='utf-8-sig'));rows=[]
    for node in data.get('markups',[]):
        if node.get('type')!='Fiducial':raise ValueError('Only new named Fiducial landmarks are accepted')
        coord=node.get('coordinateSystem');unit=node.get('coordinateUnits')
        if coord not in {'LPS','RAS'} or unit!='mm':raise ValueError('Explicit LPS/RAS and mm required')
        if node.get('parentTransformNodeID') or node.get('transformNodeID'):raise ValueError('Harden/verify transforms before export')
        for cp in node.get('controlPoints',[]):
            match=re.fullmatch(r'FDI(\d{2})_(CEJ_B|CEJ_L|INCISAL_OR_CUSP|ROOT_APEX|BC_B)',str(cp.get('label','')))
            if not match:raise ValueError('Unrecognized anatomical point label')
            status=cp.get('positionStatus')
            if status not in {'undefined','missing','defined'}:raise ValueError('Explicit non-preview point status required')
            xyz=None
            if status=='defined':
                p=np.asarray(cp.get('position',[]),dtype=float)
                if p.shape!=(3,) or not np.isfinite(p).all():raise ValueError('Invalid defined landmark position')
                xyz=(p*np.array([-1.,-1.,1.]) if coord=='RAS' else p).tolist()
            rows.append({'tooth_fdi':int(match[1]),'landmark':match[2],'annotation_status':'defined' if status=='defined' else 'pending','position_lps_mm':xyz,'source_coordinate_system':coord})
    keys=[(r['tooth_fdi'],r['landmark']) for r in rows]
    if len(set(keys))!=len(keys):raise ValueError('Duplicate point key')
    return rows

def validate_reference_rows(frame,allowed_keys,image_geometry):
    """Structure/readiness report only; no clinical or model admission is granted."""
    required={'case_id','tooth_fdi','reader_slot','landmark','annotation_status','x_lps_mm','y_lps_mm','z_lps_mm','coordinate_system','coordinate_units','image_sha256','definition_version','visibility_reason','annotator_id','annotated_at','review_status'}
    errors=[];missing=sorted(required-set(frame.columns))
    if missing:return {'structure_passed':False,'errors':['missing columns: '+','.join(missing)],'clinical_reference_released':False,'model_evaluation_allowed':False}
    scopes={getattr(r,'scope','fixed_scoring_392') for r in allowed_keys.itertuples()}
    if not scopes <= {'fixed_scoring_392','fixed_scoring_391'}:
        raise ValueError('Unknown explicit G01 whitelist scope')
    allowed={(str(r.case_id),int(r.tooth_fdi)) for r in allowed_keys.itertuples()}
    geometry={g['case_id']:g for g in image_geometry};seen=set();defined=0;pending=0;unassessable=0
    for i,r in enumerate(frame.to_dict('records')):
        try:tooth=int(r['tooth_fdi']);assert float(r['tooth_fdi'])==tooth
        except Exception:errors.append(f'row{i}:invalid FDI');continue
        case=str(r['case_id']);key=(case,tooth,str(r['reader_slot']),str(r['landmark']))
        if key in seen:errors.append(f'row{i}:duplicate key')
        seen.add(key)
        if (case,tooth) not in allowed or not case.startswith('G01_'):errors.append(f'row{i}:outside fixed G01 scoring whitelist')
        if r['reader_slot'] not in {'R1','R2'} or r['landmark'] not in CORE+('BC_B',):errors.append(f'row{i}:unknown reader/landmark')
        if r['coordinate_system']!='LPS' or r['coordinate_units']!='mm':errors.append(f'row{i}:CSV must be normalized physical LPS/mm')
        g=geometry.get(case)
        if g is None or r['image_sha256']!=g['image_sha256']:errors.append(f'row{i}:unbound or stale source image')
        state=r['annotation_status'];coords=pd.to_numeric(pd.Series([r['x_lps_mm'],r['y_lps_mm'],r['z_lps_mm']]),errors='coerce').to_numpy(float)
        rawblank=all(pd.isna(r[c]) or str(r[c]).strip()=='' for c in ['x_lps_mm','y_lps_mm','z_lps_mm'])
        if state not in STATES:errors.append(f'row{i}:invalid annotation state')
        elif state=='defined':
            defined+=1
            if not np.isfinite(coords).all():errors.append(f'row{i}:defined point needs three finite coordinates')
            elif g:
                direct=np.asarray(g['direction']).reshape(3,3);ix=np.linalg.solve(direct,coords-np.asarray(g['origin_lps_mm']))/np.asarray(g['spacing_xyz_mm'])
                if np.any(ix<0) or np.any(ix>np.asarray(g['size_xyz'])-1):errors.append(f'row{i}:point outside full corrected source CT')
            if not all(str(r[c]).strip() and not pd.isna(r[c]) for c in ['annotator_id','annotated_at']):errors.append(f'row{i}:defined point lacks reader/time provenance')
        else:
            pending+=int(state=='pending');unassessable+=int(state in {'not_visible','not_assessable'})
            if not rawblank:errors.append(f'row{i}:non-defined point must have empty coordinates, never zero-filled')
            if state!='pending' and (pd.isna(r['visibility_reason']) or not str(r['visibility_reason']).strip()):errors.append(f'row{i}:missing unassessability reason')
            if state!='pending' and not all(str(r[c]).strip() and not pd.isna(r[c]) for c in ['annotator_id','annotated_at']):errors.append(f'row{i}:unassessable decision lacks reader/time provenance')
    expected={(c,t,reader,lm) for c,t in allowed for reader in ['R1','R2'] for lm in CORE}
    corekeys={k for k in seen if k[3] in CORE};coverage_complete=corekeys==expected
    return {'structure_passed':not errors,'errors':errors,'rows':len(frame),'defined_rows':defined,'pending_rows':pending,'unassessable_rows':unassessable,'fixed_scoring_teeth':len(allowed),'core_R1_R2_key_coverage_complete':coverage_complete,'ready_for_human_review':bool(not errors and coverage_complete and pending==0),'definition_requires_physician_signature':True,'clinical_reference_released':False,'model_evaluation_allowed':False,'training_allowed':False,'interpretation':'Template integrity/readiness only; missing visibility is not negative anatomy and human attestations are never fabricated'}
