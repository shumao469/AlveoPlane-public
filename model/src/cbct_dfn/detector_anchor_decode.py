"""Explicit research decoders for a supervised FDI crop point, not a CEJ.

No teacher, label, L/P markup or diagnostic score is accepted. The default
image_only_cascade remains unchanged. A peak can be wrong or outside anatomy;
ties/boundary flags are descriptive and never silently remove teeth.
"""
from __future__ import annotations
import numpy as np
import pandas as pd
import torch
from cbct_dfn.constants import ANTERIOR_FDI
from cbct_dfn.geometry import soft_argmax_3d,continuous_index_to_physical
from cbct_dfn.dicom_io import estimate_background_value
from cbct_dfn.preprocess import prepare_detector_image,prepare_tooth_roi
from cbct_dfn.shared_e2e_inference_v2_20260810 import forward_batch
from cbct_dfn.cascade_geometry_audit import sampling_geometry_fields

@torch.no_grad()
def decode_detector_anchors(logits,prepared,*,decoder):
    if decoder not in {'global_expectation','hard_peak'}:raise ValueError('Unknown frozen decoder')
    if logits.ndim!=5 or logits.shape[:2]!=(1,12) or min(logits.shape[2:])<2:raise ValueError('Expected one 12-channel 3D detector heatmap')
    if not torch.isfinite(logits).all():raise ValueError('Nonfinite detector heatmap')
    values=logits.float();flat=values.flatten(2);peak=flat.argmax(-1)[0];d,h,w=values.shape[2:]
    peak_xyz=torch.stack([peak%w,(peak//w)%h,peak//(w*h)],-1).float()
    xyz=soft_argmax_3d(values)[0] if decoder=='global_expectation' else peak_xyz
    physical=continuous_index_to_physical(xyz.cpu().numpy(),prepared.origin_lps_mm,prepared.spacing_xyz_mm,prepared.direction)
    maxima=flat.amax(-1);ties=(flat==maxima[...,None]).sum(-1)[0]
    flags=((peak_xyz<=0)|(peak_xyz>=peak_xyz.new_tensor([w-1,h-1,d-1]))).any(-1)
    diagnostics=[{'detector_decoder':decoder,'detector_peak_ties':int(ties[c]),'detector_peak_on_input_boundary':bool(flags[c]),'uncalibrated_detector_peak_score':float(torch.sigmoid(maxima[0,c])),**{f'decoded_voxel_{ax}':float(xyz[c,i]) for i,ax in enumerate('xyz')}} for c in range(12)]
    return physical,diagnostics

@torch.no_grad()
def predict_with_detector_decoder(image,*,detector,student,detector_spec,roi_spec,mpr_spec,device,decoder):
    """Opt-in image-only pipeline, requiring an explicit frozen decoder choice."""
    background=estimate_background_value(image)
    prepared,_=prepare_detector_image(image,float(detector_spec['spacing_mm']),tuple(detector_spec['size_xyz']),background_value=background)
    tensor=torch.from_numpy(np.ascontiguousarray(prepared.image_zyx)).unsqueeze(0).float().to(device)
    anchors,qc=decode_detector_anchors(detector(tensor),prepared,decoder=decoder)
    size=np.asarray(roi_spec['size_xyz'],int);spacing=np.asarray(roi_spec['spacing_xyz_mm'],float)
    half=torch.tensor((size-1)*spacing/2,dtype=torch.float32,device=device).view(1,3)
    pixel=torch.tensor([mpr_spec['pixel_spacing_xy_mm']],dtype=torch.float32,device=device)
    rows=[]
    for c,fdi in enumerate(ANTERIOR_FDI):
        anchor=anchors[c];roi,_=prepare_tooth_roi(image,anchor,tuple(size),tuple(spacing),background_value=background)
        batch={'image':torch.from_numpy(np.ascontiguousarray(roi.image_zyx)).unsqueeze(0).float().to(device),'roi_half_extent_mm_xyz':half,'pixel_spacing_xy_mm':pixel}
        result=forward_batch(student,batch,mode='deploy',deploy_plane_symmetry_tta=True)
        values={k:float(result[k][0]) for k in ['D_pred_length_mm','F_pred_length_mm','D_aux_probability','F_probability']}
        if not all(np.isfinite(v) for v in values.values()):raise ValueError('Nonfinite deploy prediction')
        rows.append({'tooth_fdi':fdi,**{f'anchor_{ax}_lps_mm':float(anchor[i]) for i,ax in enumerate('xyz')},**values,**qc[c],**sampling_geometry_fields(student,result,anchor,half),'roi_std':float(np.std(roi.image_zyx)),'expert_geometry_used':False,'forward_mode':'deploy','anchor_semantics':'predicted_historical_crop_point_not_verified_anatomical_center'})
    return pd.DataFrame(rows)
