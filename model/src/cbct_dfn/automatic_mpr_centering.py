"""Experimental truth-free MPR centering; never changes the frozen default."""
from __future__ import annotations
import torch
from cbct_dfn.geometry import sample_three_plane_mpr
from cbct_dfn.canonical_e2e_inference import _plane_sign_symmetry_ensemble
from cbct_dfn.poststep4 import batched_endpoint_length_mm

def predicted_L_plane_center(lp_endpoints_norm, normal_lps, offset_mm, half_extent_mm_xyz):
    """Project the predicted L midpoint onto the predicted physical P plane."""
    midpoint=lp_endpoints_norm.float().mean(dim=1)*half_extent_mm_xyz.float()
    n=torch.nn.functional.normalize(normal_lps.float(),dim=-1)
    return midpoint+n*(offset_mm.float()-(midpoint*n).sum(-1))[:,None]

@torch.no_grad()
def recenter_from_predicted_L(model,batch,result,*,plane_symmetry_tta=True):
    """Use only the prior deploy output and image; no expert geometry accepted.

    This intervention changes the DF input contract and needs its own evidence.
    It is deliberately opt-in and must not replace a locked historical release.
    """
    old=result['output'];geo=dict(old['geometry']);half=batch['roi_half_extent_mm_xyz'];center=predicted_L_plane_center(old['lp']['l_endpoints_norm'],geo['sample_normal'],geo['sample_offset_mm'],half)
    if not torch.isfinite(center).all():raise ValueError('Nonfinite predicted L center')
    geo['sample_center_mm']=center;geo['sample_center_norm']=center/half
    spec=model.mpr_spec
    mpr=sample_three_plane_mpr(batch['image'],center/half,geo['sample_normal'],geo['sample_longitudinal_mm'],half.new_tensor(spec.offsets_mm).view(1,-1).expand(len(half),-1),spec.output_hw,half,half.new_tensor(spec.half_width_mm),half.new_tensor(spec.half_height_mm))
    out={'lp':old['lp'],'geometry':geo,'mpr':mpr,'df':model.df_model(mpr)}
    if not plane_symmetry_tta:raise ValueError('Experimental centering protocol requires plane-sign TTA')
    sym=_plane_sign_symmetry_ensemble(model,out);sp=batch['pixel_spacing_xy_mm'];coords=sym['coords_xy_px']
    new={'output':out,'coords_xy_px':coords,'D_pred_length_mm':batched_endpoint_length_mm(coords[:,:2],sp),'F_pred_length_mm':batched_endpoint_length_mm(coords[:,2:4],sp),'D_aux_probability':sym['probabilities'][:,0],'F_probability':sym['probabilities'][:,1],'plane_symmetry_tta':True,'MPR_centering':'experimental_predicted_L_midpoint','forward_mode':'deploy','shared_forward_api':'experimental_centering_of_shared_deploy_output'}
    for name,end in [('D',slice(0,2)),('F',slice(2,4))]:
        new[name+'_plane_sign_abs_disagreement_mm']=torch.abs(batched_endpoint_length_mm(sym['primary_coords_xy_px'][:,end],sp)-batched_endpoint_length_mm(sym['opposite_coords_xy_px_aligned'][:,end],sp))
    new['D_aux_plane_sign_abs_disagreement']=torch.abs(sym['primary_probabilities'][:,0]-sym['opposite_probabilities'][:,0]);new['F_plane_sign_abs_disagreement']=torch.abs(sym['primary_probabilities'][:,1]-sym['opposite_probabilities'][:,1])
    return new
