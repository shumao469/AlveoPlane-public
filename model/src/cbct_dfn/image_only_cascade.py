"""Image-only detector → ROI → shared deploy adapter; no annotation inputs."""
from __future__ import annotations
import numpy as np
import pandas as pd
import torch
from cbct_dfn.constants import ANTERIOR_FDI
from cbct_dfn.dicom_io import estimate_background_value
from cbct_dfn.cascade_geometry_audit import sampling_geometry_fields
from cbct_dfn.geometry import continuous_index_to_physical,soft_argmax_3d
from cbct_dfn.preprocess import prepare_detector_image,prepare_tooth_roi
from cbct_dfn.shared_e2e_inference_v2_20260810 import forward_batch

@torch.no_grad()
def predict_image_only(image,*,detector,student,detector_spec:dict,roi_spec:dict,mpr_spec:dict,device:torch.device,plane_symmetry_tta=True)->pd.DataFrame:
    """The caller binds checkpoint/config provenance before this function.

    Coordinates remain physical LPS/mm. No truth is accepted and no labels are
    loaded. Returned class decisions are unvalidated research predictions.
    """
    dsize=tuple(int(x) for x in detector_spec['size_xyz']);spacing=float(detector_spec['spacing_mm'])
    background=estimate_background_value(image)
    prepared,_=prepare_detector_image(image,spacing,dsize,background_value=background)
    tensor=torch.from_numpy(np.ascontiguousarray(prepared.image_zyx)).unsqueeze(0).float().to(device)
    logits=detector(tensor).float()
    if logits.ndim!=5 or logits.shape[0]!=1 or logits.shape[1]!=12 or not torch.isfinite(logits).all():raise ValueError('invalid detector heatmap')
    centers=soft_argmax_3d(logits)[0].cpu().numpy()
    anchors=continuous_index_to_physical(centers,prepared.origin_lps_mm,prepared.spacing_xyz_mm,prepared.direction)
    scores=torch.sigmoid(logits).flatten(2).amax(-1)[0].cpu().numpy()
    size=np.asarray(roi_spec['size_xyz'],int);sp=np.asarray(roi_spec['spacing_xyz_mm'],float)
    if size.shape!=(3,) or sp.shape!=(3,) or np.any(size<2) or np.any(sp<=0):raise ValueError('invalid ROI geometry contract')
    half=torch.tensor((size-1)*sp/2,dtype=torch.float32,device=device).view(1,3)
    pixel_sp=torch.tensor([mpr_spec['pixel_spacing_xy_mm']],dtype=torch.float32,device=device)
    rows=[]
    for channel,fdi in enumerate(ANTERIOR_FDI):
        anchor=anchors[channel]
        if not np.isfinite(anchor).all():raise ValueError('nonfinite automatic anchor')
        roi,_=prepare_tooth_roi(image,anchor,tuple(size),tuple(sp),background_value=background)
        image_tensor=torch.from_numpy(np.ascontiguousarray(roi.image_zyx)).unsqueeze(0).float().to(device)
        batch={'image':image_tensor,'roi_half_extent_mm_xyz':half,'pixel_spacing_xy_mm':pixel_sp}
        result=forward_batch(student,batch,mode='deploy',deploy_plane_symmetry_tta=plane_symmetry_tta)
        values={k:float(result[k][0].detach().cpu()) for k in ['D_pred_length_mm','F_pred_length_mm','D_aux_probability','F_probability']}
        if not all(np.isfinite(v) for v in values.values()):raise ValueError('nonfinite deploy output')
        row={'tooth_fdi':fdi,'roi_center_source':'image_only_detector','expert_geometry_used':False,'forward_mode':'deploy','anchor_x_lps_mm':float(anchor[0]),'anchor_y_lps_mm':float(anchor[1]),'anchor_z_lps_mm':float(anchor[2]),'uncalibrated_detector_peak_score':float(scores[channel]),'roi_std':float(np.std(roi.image_zyx)),**values}
        if 'output' in result:
            row.update(sampling_geometry_fields(student,result,anchor,half))
        row['D_pred']=int(values['D_pred_length_mm']>2.0);row['F_pred']=int(values['F_probability']>=.5);rows.append(row)
    return pd.DataFrame(rows)
