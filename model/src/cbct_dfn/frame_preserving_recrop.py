"""Opt-in recropping of the same image-only physical MPR frame.

Use only when the intended anatomical sampling frame stays the same. Initial
localization accuracy is unchanged. Canonical deploy defaults are untouched.
"""
import numpy as np
import torch
from cbct_dfn.translation_consistency import capture_deploy_frame,normalization_bounds,normalize_with_bounds,halo_size_for_frame,score_physical_frames
from cbct_dfn.dicom_io import estimate_background_value,resample_axis_aligned_roi,sitk_to_numpy_zyx

@torch.no_grad()
def frame_preserving_recrop(image,*,model,baseline_deploy_result,baseline_roi_center_lps_mm,target_roi_center_lps_mm,roi_size_xyz,roi_spacing_xyz_mm,pixel_spacing_xy_mm,background_value=None):
    if not baseline_deploy_result.get('plane_symmetry_tta'):raise ValueError('Frozen frame repair requires plane-sign TTA')
    frame=capture_deploy_frame(baseline_deploy_result,baseline_roi_center_lps_mm)
    background=estimate_background_value(image) if background_value is None else float(background_value)
    original=resample_axis_aligned_roi(image,baseline_roi_center_lps_mm,roi_size_xyz,roi_spacing_xyz_mm,default_value=background)
    bounds=normalization_bounds(sitk_to_numpy_zyx(original))
    size=halo_size_for_frame(frame,target_roi_center_lps_mm,roi_size_xyz,roi_spacing_xyz_mm,model.mpr_spec)
    recrop=resample_axis_aligned_roi(image,target_roi_center_lps_mm,size,roi_spacing_xyz_mm,default_value=background)
    normalized=normalize_with_bounds(sitk_to_numpy_zyx(recrop),bounds)[None]
    tensor=torch.from_numpy(np.ascontiguousarray(normalized)).float().unsqueeze(0).to(frame.center.device)
    half=frame.center.new_tensor(((np.asarray(size)-1)*np.asarray(roi_spacing_xyz_mm)/2)[None])
    pixel=frame.center.new_tensor(np.asarray(pixel_spacing_xy_mm).reshape(1,2))
    result=score_physical_frames(model,tensor,target_roi_center_lps_mm,half,pixel,[frame])
    result.update({'physical_frame':frame,'halo_size_xyz':size,'normalization_bounds':bounds,'forward_mode':'deploy','repair_contract':'experimental_same_physical_frame_anchored_bounds_halo','original_canonical_default_changed':False})
    return result
