"""Physical-frame translation controls and one anchored normalization/halo repair.

No expert P/L or diagnostic labels are accepted. A captured frame must originate
from shared deploy inference. This module does not change canonical defaults.
"""
from dataclasses import dataclass
import numpy as np
import torch
from cbct_dfn.advanced_models import inplane_basis_torch
from cbct_dfn.canonical_e2e_inference import _plane_sign_symmetry_ensemble
from cbct_dfn.geometry import sample_three_plane_mpr,make_mpr_grid_normalized
from cbct_dfn.poststep4 import batched_endpoint_length_mm

@dataclass(frozen=True)
class PhysicalFrame:
    center: torch.Tensor
    normal: torch.Tensor
    longitudinal: torch.Tensor

def capture_deploy_frame(result,roi_center):
    if result.get('forward_mode')!='deploy':raise ValueError('A frame must come from deploy-only inference')
    g=result['output']['geometry'];c=g['sample_center_mm'].detach().clone();r=c.new_tensor(np.asarray(roi_center)).view(1,3)
    return PhysicalFrame(c+r,g['sample_normal'].detach().clone(),g['sample_longitudinal_mm'].detach().clone())

def plane_foot_at_roi(frame,roi_center):
    r=frame.center.new_tensor(np.asarray(roi_center)).view(1,3)
    return PhysicalFrame(r+frame.normal*((frame.center-r)*frame.normal).sum(-1,keepdim=True),frame.normal,frame.longitudinal)

def predicted_plane_at_reference_window(predicted,reference,*,use_predicted_longitudinal=False):
    # Sign-align the normal AND the signed plane equation, preserving the same physical plane.
    sign=torch.where((predicted.normal*reference.normal).sum(-1,keepdim=True)<0,-1.,1.)
    n=predicted.normal*sign;c=reference.center+n*((predicted.center-reference.center)*n).sum(-1,keepdim=True)
    return PhysicalFrame(c,n,predicted.longitudinal if use_predicted_longitudinal else reference.longitudinal)

def normalization_bounds(raw):
    finite=np.asarray(raw,dtype=np.float32);finite=finite[np.isfinite(finite)]
    if not finite.size:raise ValueError('No finite normalization reference')
    low,high=np.percentile(finite,[.5,99.5]);high=high if high>low else low+1.
    return float(low),float(high)

def normalize_with_bounds(raw,bounds):
    low,high=bounds
    if not np.isfinite([low,high]).all() or high<=low:raise ValueError('Invalid anchored normalization bounds')
    out=np.clip(np.asarray(raw,dtype=np.float32),low,high);return ((out-low)/(high-low)).astype(np.float32)

def halo_size_for_frame(frame,roi_center,size_xyz,spacing_xyz,spec):
    u,v,n=inplane_basis_torch(frame.normal,frame.longitudinal)
    extent=(u.abs()*spec.half_width_mm+v.abs()*spec.half_height_mm+n.abs()*max(abs(float(x)) for x in spec.offsets_mm))[0].cpu().numpy()
    required=np.abs(frame.center[0].cpu().numpy()-np.asarray(roi_center))+extent
    base=np.asarray(size_xyz,int);spacing=np.asarray(spacing_xyz,float);half=(base-1)*spacing/2
    # One additional voxel protects the trilinear interpolation support; no fitted padding margin.
    pad=np.ceil(np.maximum(required-half,0)/spacing).astype(int)+1
    return tuple(int(x) for x in base+2*pad)

@torch.no_grad()
def score_physical_frames(model,roi_tensor,roi_center,half_extent,pixel_spacing,frames):
    b=len(frames)
    if roi_tensor.shape[0]!=1 or b<1:raise ValueError('One physical ROI and at least one frame required')
    centers=torch.cat([f.center for f in frames]);normals=torch.cat([f.normal for f in frames]);long=torch.cat([f.longitudinal for f in frames]);r=centers.new_tensor(np.asarray(roi_center)).view(1,3);half=half_extent.expand(b,-1);spec=model.mpr_spec
    args={'center_xyz_norm':(centers-r)/half,'normal_xyz':normals,'longitudinal_xyz':long,'offsets_mm':half.new_tensor(spec.offsets_mm).view(1,-1).expand(b,-1),'output_hw':spec.output_hw,'roi_half_extent_mm_xyz':half,'mpr_half_width_mm':half.new_tensor(spec.half_width_mm),'mpr_half_height_mm':half.new_tensor(spec.half_height_mm)}
    mpr=sample_three_plane_mpr(roi_tensor.expand(b,-1,-1,-1,-1).contiguous(),**args);grid=make_mpr_grid_normalized(**args)
    if not torch.isfinite(mpr).all():raise ValueError('Nonfinite transported MPR')
    output={'mpr':mpr,'df':model.df_model(mpr)};sym=_plane_sign_symmetry_ensemble(model,output);coords=sym['coords_xy_px'];sp=pixel_spacing.expand(b,-1)
    return {'D_pred_length_mm':batched_endpoint_length_mm(coords[:,:2],sp),'F_pred_length_mm':batched_endpoint_length_mm(coords[:,2:4],sp),'D_aux_probability':sym['probabilities'][:,0],'F_probability':sym['probabilities'][:,1],'MPR_outside_ROI_fraction':(grid.abs()>1).any(-1).float().mean(dim=(1,2,3)),'mpr':mpr}

def frame_differences(frame,base):
    delta=frame.center-base.center;n=base.normal
    def angle(a,b,signless=False):
        a=torch.nn.functional.normalize(a.float(),dim=-1);b=torch.nn.functional.normalize(b.float(),dim=-1);dot=(a*b).sum(-1);dot=dot.abs() if signless else dot;return float(torch.rad2deg(torch.acos(dot.clamp(-1,1)))[0])
    return {'P_angle_to_base_deg':angle(frame.normal,base.normal,True),'plane_distance_at_base_center_mm':float(abs(((base.center-frame.center)*frame.normal).sum(-1)[0])),'MPR_tangent_shift_from_base_mm':float((delta-n*(delta*n).sum(-1,keepdim=True)).norm()),'MPR_normal_shift_from_base_mm':float(abs((delta*n).sum(-1)[0])),'L_direction_change_deg':angle(frame.longitudinal,base.longitudinal)}
