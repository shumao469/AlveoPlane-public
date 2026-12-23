"""Deploy-only physical window transport and exact sign-view diagnostics."""
from dataclasses import dataclass
import numpy as np
import torch
from cbct_dfn.geometry import make_mpr_grid_normalized, sample_three_plane_mpr, soft_argmax_2d
from cbct_dfn.canonical_e2e_inference import _plane_sign_symmetry_ensemble
from cbct_dfn.poststep4 import batched_endpoint_length_mm


@dataclass(frozen=True)
class AutomaticPhysicalFrame:
    center_lps_mm: torch.Tensor
    normal: torch.Tensor
    longitudinal: torch.Tensor


def image_only_batch(image, half, pixel):
    if image.ndim!=5 or tuple(half.shape)!=(1,3) or tuple(pixel.shape)!=(1,2):
        raise ValueError('Expected one B1C1 3D ROI and physical scale tensors')
    if not all(torch.isfinite(t).all() for t in (image,half,pixel)) or not (half>0).all() or not (pixel>0).all():
        raise ValueError('Invalid deploy input/scale')
    return {'image':image,'roi_half_extent_mm_xyz':half,'pixel_spacing_xy_mm':pixel}


def capture_automatic_frame(result, auto_center):
    if result.get('forward_mode')!='deploy' or not result.get('plane_symmetry_tta'):
        raise ValueError('A window must originate in deploy-only sign-TTA inference')
    geometry=result['output']['geometry']
    center=torch.as_tensor(np.asarray(auto_center),dtype=torch.float64,device=geometry['sample_center_mm'].device).reshape(1,3)
    n=geometry['sample_normal'].detach().clone()
    longitudinal=geometry['sample_longitudinal_mm'].detach().clone()
    q=center+geometry['sample_center_mm'].detach().double()
    if not all(torch.isfinite(t).all() for t in (q,n,longitudinal)) or not torch.allclose(n.norm(dim=-1),n.new_ones(1),atol=1e-5,rtol=0):
        raise ValueError('Invalid automatic physical frame')
    return AutomaticPhysicalFrame(q,n,longitudinal)


def relative_window(frame, target_center):
    target=torch.as_tensor(np.asarray(target_center),dtype=torch.float64,device=frame.center_lps_mm.device).reshape(1,3)
    if not torch.isfinite(target).all(): raise ValueError('Nonfinite recrop origin')
    return frame.center_lps_mm-target


def plane_foot_negative_control(frame, target_center):
    target=torch.as_tensor(np.asarray(target_center),dtype=torch.float64,device=frame.center_lps_mm.device).reshape(1,3)
    normal=frame.normal.double()
    q=target+normal*((frame.center_lps_mm-target)*normal).sum(-1,keepdim=True)
    return AutomaticPhysicalFrame(q,frame.normal,frame.longitudinal)


def grid_args(model,batch,frame,roi_center,normal_sign=1):
    if normal_sign not in (-1,1): raise ValueError('Only exact plane signs permitted')
    half=batch['roi_half_extent_mm_xyz']
    q=relative_window(frame,roi_center).to(half.dtype)
    spec=model.mpr_spec
    return dict(center_xyz_norm=q/half,normal_xyz=frame.normal*normal_sign,longitudinal_xyz=frame.longitudinal,
        offsets_mm=half.new_tensor(spec.offsets_mm).reshape(1,-1),output_hw=spec.output_hw,
        roi_half_extent_mm_xyz=half,mpr_half_width_mm=half.new_tensor(spec.half_width_mm),
        mpr_half_height_mm=half.new_tensor(spec.half_height_mm))


def sample_frame(model,batch,frame,roi_center,normal_sign=1):
    args=grid_args(model,batch,frame,roi_center,normal_sign)
    return sample_three_plane_mpr(batch['image'],**args),make_mpr_grid_normalized(**args)


def score_mpr(model,mpr,pixel):
    output={'mpr':mpr,'df':model.df_model(mpr)}
    symmetry=_plane_sign_symmetry_ensemble(model,output)
    return {'D_pred_length_mm':batched_endpoint_length_mm(symmetry['coords_xy_px'][:,:2],pixel),
            'F_probability':symmetry['probabilities'][:,1],'output':output,'symmetry':symmetry}


def raw_D_length(df,pixel):
    coords=soft_argmax_2d(df['endpoint_logits'].float())
    return batched_endpoint_length_mm(coords[:,:2],pixel)


@torch.no_grad()
def exact_view_audit(model,result,batch,frame,roi_center):
    mpr=result['output']['mpr']
    views={'identity':result['output']['df']}
    for name,dims in [('channel_reverse_only',(1,)),('width_mirror_only',(3,)),('channel_reverse_and_width_mirror',(1,3))]:
        views[name]=model.df_model(torch.flip(mpr,dims=dims))
    opposite=views['channel_reverse_and_width_mirror']
    direct,negative_grid=sample_frame(model,batch,frame,roi_center,-1)
    _,base_grid=sample_frame(model,batch,frame,roi_center,1)
    direct_df=model.df_model(direct)
    swapped=_plane_sign_symmetry_ensemble(model,{'mpr':torch.flip(mpr,dims=(1,3)),'df':opposite})
    pixel=batch['pixel_spacing_xy_mm']
    raw={}
    for name,df in views.items():
        raw['F_logit_'+name]=float(df['class_logits'][0,1])
        raw['F_probability_'+name]=float(torch.sigmoid(df['class_logits'].float())[0,1])
    p=raw['F_probability_identity'];o=raw['F_probability_channel_reverse_and_width_mirror']
    old_reconstruction=2*float(result['F_probability'][0])-p
    raw.update(
        opposite_reconstruction_abs_error=abs(old_reconstruction-o),
        opposite_reconstruction_decision_diff=bool((old_reconstruction>=.5)!=(o>=.5)),
        F_probability=float(result['F_probability'][0]),D_pred_length_mm=float(result['D_pred_length_mm'][0]),
        sign_grid_max_error_mm=float(((negative_grid-torch.flip(base_grid,dims=(1,3)))*batch['roi_half_extent_mm_xyz'].reshape(1,1,1,1,3)).norm(dim=-1).max()),
        sign_mpr_max_abs_error=float((direct-torch.flip(mpr,dims=(1,3))).abs().max()),
        sign_direct_F_abs_error=float((torch.sigmoid(direct_df['class_logits'].float())[:,1]-torch.sigmoid(opposite['class_logits'].float())[:,1]).abs().max()),
        sign_direct_D_abs_error_mm=float((raw_D_length(direct_df,pixel)-raw_D_length(opposite,pixel)).abs().max()),
        TTA_exchange_F_abs_error=float((swapped['probabilities'][:,1]-result['F_probability']).abs().max()),
        TTA_exchange_D_abs_error_mm=float((batched_endpoint_length_mm(swapped['coords_xy_px'][:,:2],pixel)-result['D_pred_length_mm']).abs().max()))
    n=frame.normal[0]
    index=int(n.abs().argmax())
    raw.update(normal_dominant_axis=index,normal_dominant_sign=1 if float(n[index])>=0 else -1,
               primary_F_probability=float(result['plane_sign_primary_probabilities'][0,1]),
               opposite_F_probability=float(result['plane_sign_opposite_probabilities'][0,1]))
    lp=result['output']['lp']
    flipped={**lp,'p_normal_lps':-lp['p_normal_lps'],'p_offset_mm':-lp['p_offset_mm']}
    g=model._sampling_geometry(flipped,batch['roi_half_extent_mm_xyz'],None,None,None,None,1.)
    base=result['output']['geometry']
    raw['normal_offset_pair_center_error_mm']=float((g['sample_center_mm']-base['sample_center_mm']).norm(dim=-1).max())
    return raw
