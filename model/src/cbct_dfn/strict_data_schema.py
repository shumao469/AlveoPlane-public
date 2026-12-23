"""Actual NPY headers/small targets only; image pixels are never materialized."""
from pathlib import Path
import json,zipfile
import numpy as np
from .strict_oof_runtime import UnconfirmedLineage,file_sha

SCHEMAS={
 'detector':{'centers_xyz':(12,3),'center_mask':(12,),'spacing_xyz_mm':(3,), 'size_xyz':(3,), 'origin_lps_mm':(3,), 'direction':(9,)},
 'LP':{'l_endpoints_norm':(2,3),'l_mask':(),'p_normal_lps':(3,),'p_offset_mm':(),'p_mask':()},
 'DF':{'d_endpoints_xy':(2,2),'f_endpoints_xy':(2,2),'d_endpoint_mask':(),'f_endpoint_mask':(), 'd_positive':(),'f_positive':(),'d_length_mm':(),'f_length_mm':(),'pixel_spacing_xy_mm':(2,)},
 'E2E':{'l_endpoints_norm':(2,3),'l_mask':(),'p_normal_lps':(3,),'p_offset_mm':(),'p_mask':(),
    'd_endpoints_norm':(2,3),'f_endpoints_norm':(2,3),'d_endpoint_mask':(),'f_endpoint_mask':(),
    'd_positive':(),'f_positive':(),'d_length_mm':(),'f_length_mm':(),'roi_half_extent_mm_xyz':(3,),
    'roi_center_lps_mm':(3,),'roi_spacing_xyz_mm':(3,),'pixel_spacing_xy_mm':(2,)},
}
EXTRA={'roi_size_xyz','roi_origin_lps_mm','roi_direction','roi_center_lps_mm','roi_spacing_xyz_mm',
    'plane_center_lps_mm','plane_u_lps','plane_v_lps','plane_normal_lps','adjacent_offsets_mm'}

def npz_headers(path):
    result={}
    with zipfile.ZipFile(path) as z:
        for name in z.namelist():
            if '/' in name or not name.endswith('.npy'):raise UnconfirmedLineage('Unexpected NPZ member path')
            with z.open(name) as f:
                version=np.lib.format.read_magic(f)
                if version==(1,0):shape,order,dtype=np.lib.format.read_array_header_1_0(f)
                elif version==(2,0):shape,order,dtype=np.lib.format.read_array_header_2_0(f)
                else:raise UnconfirmedLineage('Unsupported NPY header version')
            result[name[:-4]]={'shape':list(shape),'dtype':str(dtype),'fortran_order':bool(order)}
    return result

def read_schema(path,family):
    before=file_sha(path);headers=npz_headers(path);expected=SCHEMAS[family]
    if 'image' not in headers:raise UnconfirmedLineage('Missing image array header')
    image=headers['image'];shape=image['shape']
    channels=3 if family=='DF' else 1;dimensions=3 if family=='DF' else 4
    if len(shape)!=dimensions or shape[0]!=channels or image['dtype']!='float32':raise UnconfirmedLineage('Image axis/channel/dtype schema mismatch')
    values={}
    with np.load(path,allow_pickle=False) as data:
        for name,expectedshape in expected.items():
            if name not in headers or tuple(headers[name]['shape'])!=expectedshape:raise UnconfirmedLineage('Missing/wrong target shape: '+name)
            value=data[name]
            if value.size>128 or not np.issubdtype(value.dtype,np.number) or not np.isfinite(value).all():raise UnconfirmedLineage('Nonfinite/non-numeric or unexpectedly large target array')
            values[name]=value
        for name in EXTRA:
            if name in headers and name not in values:
                if int(np.prod(headers[name]['shape'] or [1]))>128:raise UnconfirmedLineage('Geometry field is too large')
                values[name]=data[name]
                if not np.issubdtype(values[name].dtype,np.number) or not np.isfinite(values[name]).all():
                    raise UnconfirmedLineage('Nonfinite/non-numeric geometry field: '+name)
    if file_sha(path)!=before:raise UnconfirmedLineage('NPZ changed while reading header/targets')
    values['_image_shape']=shape
    return headers,values,{'path':str(path),'sha256':before,'family':family,'image_shape':shape,
        'image_dtype':image['dtype'],'actual_image_array_opened':False,'small_target_arrays_checked':sorted(k for k in values if k!='_image_shape')}

def validate_component_handshake(component,records,geometry_by_key,case_ids,*,fixed_epoch):
    # Descriptors are actual-cache/geometry inspections, never a batch/model forward.
    needed={'detector':['detector'],'LP':['LP'],'DF':['DF'],'joint':['LP','DF'],'E2E':['E2E'],'refined':['E2E']}[component]
    counts={}
    physical=[r for r in geometry_by_key.values() if r['case_id'] in case_ids]
    tooths={(r['case_id'],r['tooth_fdi']) for r in physical};copies={(r['case_id'],r['tooth_fdi'],r['copy_index']) for r in physical}
    for family in needed:
        own=[r for r in records if r['family']==family and r['case_id'] in case_ids]
        if not own:raise UnconfirmedLineage('Missing actual component data/schema records')
        if any(not r.get('structure_valid',False) for r in own):raise UnconfirmedLineage('Actual NPZ/schema failure in training subset')
        if any(r.get('matches_frozen_spatial_shape') is False for r in own):raise UnconfirmedLineage('Frozen spatial shape mismatch')
        if family in ('LP','E2E') and ({(r['case_id'],r['tooth_fdi'],r['copy_index']) for r in own}!=copies or len(own)!=len(copies)):raise UnconfirmedLineage('Missing/duplicate actual ROI pair schema')
        if family=='DF' and ({(r['case_id'],r['tooth_fdi']) for r in own}!=tooths or len(own)!=len(tooths)):raise UnconfirmedLineage('Missing/duplicate actual MPR schema')
        if family=='detector' and {r['case_id'] for r in own}!=set(case_ids):raise UnconfirmedLineage('Detector case schema coverage mismatch')
        if family=='detector' and any(r.get('matches_corrected_detector_frame') is not True for r in own):raise UnconfirmedLineage('Historical detector cache frame disagrees with corrected source')
        if any(r.get('geometry_valid') is not True for r in own):raise UnconfirmedLineage('Actual cache geometry failed or unconfirmed')
        counts[family]=len(own)
    keys=[k for k,r in geometry_by_key.items() if r['case_id'] in case_ids]
    if component!='detector' and any(not geometry_by_key[k]['geometry_valid'] for k in keys):raise UnconfirmedLineage('Actual physical target/ROI geometry failed')
    return {'component':component,'actual_schema_record_counts':counts,'physical_ROI_records':len(keys),
        'historical_detector_cache_frame_mismatches':sum(r.get('matches_corrected_detector_frame') is False for r in records if r['family']=='detector' and r['case_id'] in case_ids),
        'configured_final_epoch':fixed_epoch,'epochs_executed':0,'pixel_batch_materialized':False,
        'actual_loss_or_state_dict_verified':False,'live_training_admitted':False,'actual_autoROI_ready':False}

def prepare_geometry_zero_epoch(context,root,catalog,supervision,node_id,*,loader,records,geometry_by_key,training_manifest):
    """Stage16 train-only dispatch plus actual header/target handshake. Never a batch."""
    from .strict_component_adapters import ADAPTERS
    n=context.node(node_id)
    parent=ADAPTERS[n['component']]().prepare_zero_epoch(context,root,catalog,supervision,node_id,
        loader=loader,training_manifest=training_manifest)
    cases=sorted({r['case_id'] for r in supervision.training_rows(node_id)})
    try:
        physical=validate_component_handshake(n['component'],records,geometry_by_key,cases,fixed_epoch=n['epochs'])
        status='PASS_SCHEMA_ONLY'
    except UnconfirmedLineage as exc:
        physical={'error':str(exc),'live_training_admitted':False,'actual_autoROI_ready':False}
        status='BLOCKED_ACTUAL_INPUT'
    return {'node_id':node_id,'component':n['component'],'own_training_cases':cases,
        'parent_zero_epoch':parent,'actual_data_handshake':physical,'actual_data_status':status,
        'epochs_executed':0,'real_model_loads':0,'pixel_batch_materialized':False}
