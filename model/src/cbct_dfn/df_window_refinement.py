"""Single-pass, truth-free DF endpoint midpoint window refinement.

This is a separately versioned engineering intervention, not canonical deploy.
The P normal/offset and L direction are frozen from the original deploy pass.
"""
from __future__ import annotations
import numpy as np
import torch
from cbct_dfn.canonical_e2e_inference import _plane_sign_symmetry_ensemble
from cbct_dfn.poststep4 import batched_endpoint_length_mm
from cbct_dfn.geometry import sample_three_plane_mpr
from cbct_dfn.preprocess import prepare_tooth_roi

def predicted_D_midpoint_shift_mm(coords_xy_px,geometry,output_hw,pixel_spacing_xy_mm):
    h,w=output_hw
    midpoint=coords_xy_px[:,0:2].float().mean(1)
    delta=(midpoint-midpoint.new_tensor([(w-1)/2,(h-1)/2]))*pixel_spacing_xy_mm.float()
    shift=geometry['sample_u']*delta[:,0,None]+geometry['sample_v']*delta[:,1,None]
    if not torch.isfinite(shift).all():raise ValueError('Nonfinite predicted DF window shift')
    return shift

@torch.no_grad()
def refine_window_once(image,*,model,deploy_batch,deploy_result,roi_center_lps_mm,roi_size_xyz,roi_spacing_xyz_mm,background_value):
    if deploy_result.get('forward_mode')!='deploy':raise ValueError('DF window refinement accepts deploy-only outputs')
    if not deploy_result.get('plane_symmetry_tta'):raise ValueError('Plane-sign TTA required by the fixed protocol')
    if deploy_batch['image'].shape[0]!=1:raise ValueError('One physical image/ROI per refinement')
    old=deploy_result['output'];geo=dict(old['geometry']);spec=model.mpr_spec;half=deploy_batch['roi_half_extent_mm_xyz']
    shift=predicted_D_midpoint_shift_mm(deploy_result['coords_xy_px'],geo,spec.output_hw,deploy_batch['pixel_spacing_xy_mm'])
    anchor=np.asarray(roi_center_lps_mm,dtype=float).reshape(3)+shift[0].cpu().numpy()
    roi,_=prepare_tooth_roi(image,anchor,roi_size_xyz,roi_spacing_xyz_mm,background_value=background_value)
    array=torch.from_numpy(np.ascontiguousarray(roi.image_zyx)).float().unsqueeze(0).to(half.device)
    # The shift lies in P, hence its physical signed offset and L direction stay fixed.
    mpr=sample_three_plane_mpr(array,geo['sample_center_norm'],geo['sample_normal'],geo['sample_longitudinal_mm'],half.new_tensor(spec.offsets_mm).view(1,-1),spec.output_hw,half,half.new_tensor(spec.half_width_mm),half.new_tensor(spec.half_height_mm))
    output={'lp':old['lp'],'geometry':geo,'mpr':mpr,'df':model.df_model(mpr),'lp_geometry_frozen_before_recentering':True}
    sym=_plane_sign_symmetry_ensemble(model,output);coords=sym['coords_xy_px'];sp=deploy_batch['pixel_spacing_xy_mm']
    res={'output':output,'coords_xy_px':coords,'D_pred_length_mm':batched_endpoint_length_mm(coords[:,:2],sp),'F_pred_length_mm':batched_endpoint_length_mm(coords[:,2:4],sp),'D_aux_probability':sym['probabilities'][:,0],'F_probability':sym['probabilities'][:,1],'plane_symmetry_tta':True,'forward_mode':'deploy','MPR_centering':'single_pass_predicted_D_midpoint','window_shift_mm':shift,'refined_roi_center_lps_mm':anchor,'refined_roi_std':float(np.std(roi.image_zyx))}
    return res
