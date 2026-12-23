"""Functional loss-only backend. No dataset pixels, network, optimizer or epoch API."""
import torch
import torch.nn.functional as F
from .strict_oof_runtime import UnconfirmedLineage
from .losses import lp_loss,df_loss
from .advanced_losses import detector_v2_loss,gaussian_heatmaps_2d_torch,project_roi_points_to_mpr_xy
from .geometry import normalize_torch,soft_argmax_2d,endpoint_length_mm
from .refinement import plane_angle_to_target

def binary_mask(batch,name):
    if name not in batch:raise UnconfirmedLineage('Missing explicit mask: '+name)
    x=batch[name].float()
    if not torch.isfinite(x).all() or not ((x==0)|(x==1)).all():raise UnconfirmedLineage('Invalid binary mask: '+name)
    return x

def masks(batch):
    e=binary_mask(batch,'sample_eligible')
    if e.ndim!=1:raise UnconfirmedLineage('Eligibility must have shape [B]')
    m={'sample_eligible':e}
    for name in ['d_known_mask','f_known_mask','l_mask','p_mask','d_endpoint_mask','f_endpoint_mask']:
        x=binary_mask(batch,name)
        if x.shape!=e.shape or (x>e).any():raise UnconfirmedLineage('Mask exceeds eligibility or batch shape: '+name)
        m[name]=x
    for task in ['d','f']:
        if (m[task+'_endpoint_mask']>m[task+'_known_mask']).any():raise UnconfirmedLineage('Endpoint supervision without known task')
    return m

def safe(value,mask,name):
    value=value.float();expanded=mask.bool()
    while expanded.ndim<value.ndim:expanded=expanded.unsqueeze(-1)
    if value.shape[0]!=mask.shape[0]:raise UnconfirmedLineage('Batch size mismatch: '+name)
    expanded=expanded.expand_as(value)
    if not torch.isfinite(value[expanded]).all():raise UnconfirmedLineage('Nonfinite active target/output: '+name)
    return torch.where(expanded,value,torch.zeros_like(value))

def mean_active(values,mask):
    expanded=mask.float()
    while expanded.ndim<values.ndim:expanded=expanded.unsqueeze(-1)
    expanded=expanded.expand_as(values)
    return (torch.where(expanded.bool(),values,torch.zeros_like(values))*expanded).sum()/expanded.sum().clamp_min(1)

def class_mask(m):return torch.stack([m['d_known_mask'],m['f_known_mask']],1)
def endpoint_mask(m):return torch.stack([m['d_endpoint_mask'],m['f_endpoint_mask']],1)

def strict_lp_loss(outputs,batch,**kwargs):
    m=masks(batch);b=dict(batch);o=dict(outputs)
    for key,mask in [('l_endpoints_norm',m['l_mask']),('p_normal_lps',m['p_mask']),('p_offset_mm',m['p_mask'])]:
        b[key]=safe(batch[key],mask,key);o[key]=safe(outputs[key],mask,key)
    active=m['p_mask'].bool()
    if (b['p_normal_lps'][active].norm(dim=-1)<=1e-8).any() or (o['p_normal_lps'][active].norm(dim=-1)<=1e-8).any():raise UnconfirmedLineage('Zero active P normal')
    return lp_loss(o,b,**kwargs)

def strict_df_loss(outputs,batch,**kwargs):
    m=masks(batch);cm=class_mask(m);em=endpoint_mask(m);b=dict(batch);o=dict(outputs)
    channel=torch.stack([em[:,0],em[:,0],em[:,1],em[:,1]],1)
    for key,mask in [('endpoint_logits',channel),('class_logits',cm),('length_mm_aux',em)]:o[key]=safe(outputs[key],mask,key)
    b['endpoint_heatmaps']=safe(batch['endpoint_heatmaps'],channel,'heatmap target')
    for task in ['d','f']:
        for suffix in ['endpoints_xy','length_mm']:b[task+'_'+suffix]=safe(batch[task+'_'+suffix],m[task+'_endpoint_mask'],task+'_'+suffix)
        b[task+'_positive']=safe(batch[task+'_positive'],m[task+'_known_mask'],task+' class')
        active=m[task+'_known_mask'].bool();label=b[task+'_positive'][active]
        if not ((label==0)|(label==1)).all():raise UnconfirmedLineage('Known class must be binary')
    spacing=safe(batch['pixel_spacing_xy_mm'],m['sample_eligible'],'spacing')
    if (spacing[m['sample_eligible'].bool()]<=0).any():raise UnconfirmedLineage('Nonpositive active spacing')
    b['pixel_spacing_xy_mm']=torch.where(m['sample_eligible'][:,None].bool(),spacing,torch.ones_like(spacing))
    class_weight=kwargs.pop('class_weight',1.)
    geometry,parts=df_loss(o,b,class_weight=0.,**kwargs)
    target=torch.stack([b['d_positive'],b['f_positive']],1)
    classification=mean_active(F.binary_cross_entropy_with_logits(o['class_logits'],target,reduction='none'),cm)
    parts['class_bce']=classification.detach()
    return geometry+class_weight*classification,parts

def strict_detector_loss(outputs,batch,**kwargs):
    e=binary_mask(batch,'sample_eligible');known=binary_mask(batch,'center_annotation_known_mask');bounds=binary_mask(batch,'center_in_bounds_mask')
    if known.shape!=bounds.shape or known.shape!=outputs.shape[:2] or e.shape!=outputs.shape[:1]:raise UnconfirmedLineage('Detector mask shape mismatch')
    if (known>e[:,None]).any() or (bounds>known).any():raise UnconfirmedLineage('Detector mask exceeds annotation eligibility')
    mask=known*bounds;b=dict(batch);b['center_mask']=mask
    b['heatmap']=safe(batch['heatmap'],mask,'detector heatmap');b['centers_xyz']=safe(batch['centers_xyz'],mask,'detector centers')
    spacing=safe(batch['spacing_xyz_mm'],e,'detector spacing')
    if (spacing[e.bool()]<=0).any():raise UnconfirmedLineage('Nonpositive detector spacing')
    b['spacing_xyz_mm']=torch.where(e[:,None].bool(),spacing,torch.ones_like(spacing))
    return detector_v2_loss(safe(outputs,mask,'detector logits'),b,**kwargs)

def strict_joint_loss(outputs,batch,*,output_hw,sigma_px,lp_weight=1.,df_weight=1.):
    m=masks(batch);b=dict(batch)
    coords=[safe(batch[t+'_endpoints_xy'],m[t+'_endpoint_mask'],t+' XY') for t in ['d','f']]
    b['endpoint_heatmaps']=gaussian_heatmaps_2d_torch(torch.cat(coords,1),output_hw,sigma_px)
    lp,lp_parts=strict_lp_loss(outputs['lp'],b);df,df_parts=strict_df_loss(outputs['df'],b)
    return lp_weight*lp+df_weight*df,{**{'lp_'+k:v for k,v in lp_parts.items()},**{'df_'+k:v for k,v in df_parts.items()}}

def projected_batch(outputs,batch,output_hw,pixel_spacing_xy_mm,sigma_px):
    m=masks(batch);b=dict(batch);e=m['sample_eligible'];geom={k:safe(v,e,'geometry '+k) for k,v in outputs['geometry'].items()}
    # Inactive rows use harmless basis metadata; no MPR/pixel sampler is called.
    for key,fallback in [('sample_normal',[0.,0.,1.]),('sample_longitudinal_mm',[0.,1.,0.])]:
        default=geom[key].new_tensor(fallback).expand_as(geom[key]);geom[key]=torch.where(e[:,None].bool(),geom[key],default)
    half=safe(batch['roi_half_extent_mm_xyz'],e,'ROI half extent')
    if (half[e.bool()]<=0).any():raise UnconfirmedLineage('Nonpositive ROI half extent')
    half=torch.where(e[:,None].bool(),half,torch.ones_like(half));planes={}
    h,w=output_hw
    for task in ['d','f']:
        norm=safe(batch[task+'_endpoints_norm'],m[task+'_endpoint_mask'],task+' normalized endpoints')
        xy,distance=project_roi_points_to_mpr_xy(norm,half,geom['sample_center_mm'],geom['sample_normal'],geom['sample_longitudinal_mm'],output_hw,pixel_spacing_xy_mm)
        inside=(torch.isfinite(xy).all((1,2)) & (xy[...,0]>=0).all(1) & (xy[...,0]<=w-1).all(1) & (xy[...,1]>=0).all(1) & (xy[...,1]<=h-1).all(1))
        b[task+'_endpoints_xy']=xy.detach();b[task+'_endpoint_mask']=m[task+'_endpoint_mask']*inside.float()
        planes[task]=mean_active(distance.mean(-1),m[task+'_endpoint_mask'])
    b['endpoint_heatmaps']=gaussian_heatmaps_2d_torch(torch.cat([b['d_endpoints_xy'],b['f_endpoints_xy']],1).detach(),output_hw,sigma_px)
    return b,planes

def strict_e2e_loss(outputs,batch,*,output_hw,pixel_spacing_xy_mm,sigma_px,lp_weight=1.,df_weight=1.,plane_endpoint_weight=.1):
    b,planes=projected_batch(outputs,batch,output_hw,pixel_spacing_xy_mm,sigma_px)
    lp,lp_parts=strict_lp_loss(outputs['lp'],batch);df,df_parts=strict_df_loss(outputs['df'],b)
    penalty=planes['d']+planes['f'];total=lp_weight*lp+df_weight*df+plane_endpoint_weight*penalty
    return total,{**{'lp_'+k:v for k,v in lp_parts.items()},**{'df_'+k:v for k,v in df_parts.items()},
        'lp_total':lp.detach(),'df_total':df.detach(),'endpoint_to_sampled_plane_mm':penalty.detach()}

def strict_refined_loss(output_a,output_b,batch_a,batch_b,*,sample_weight,pos_weight,output_hw,pixel_spacing_xy_mm,sigma_px,
    lp_weight,df_weight,plane_endpoint_weight,focal_gamma,focal_weight,p_angle_weight,pair_normal_weight,pair_offset_weight,pair_probability_weight,pair_length_weight):
    ma=masks(batch_a);mb=masks(batch_b)
    for key in ['case_id','tooth_fdi']:
        if list(batch_a[key])!=list(batch_b[key]):raise UnconfirmedLineage('Paired patient/tooth mismatch')
    if list(batch_a['copy_index'])!=[0]*len(ma['sample_eligible']) or list(batch_b['copy_index'])!=[1]*len(mb['sample_eligible']):raise UnconfirmedLineage('Pair requires distinct frozen c0/c1')
    if not torch.isfinite(sample_weight).all() or not (sample_weight==1).all():raise UnconfirmedLineage('Uniform fixed sample weights required')
    if pos_weight.shape!=(2,) or not torch.isfinite(pos_weight).all() or (pos_weight<=0).any():raise UnconfirmedLineage('Invalid fixed pos_weight')
    base=[];focal=[];angle=[];projected=[]
    for o,b,m in [(output_a,batch_a,ma),(output_b,batch_b,mb)]:
        loss,_=strict_e2e_loss(o,b,output_hw=output_hw,pixel_spacing_xy_mm=pixel_spacing_xy_mm,sigma_px=sigma_px,lp_weight=lp_weight,df_weight=df_weight,plane_endpoint_weight=plane_endpoint_weight);base.append(loss)
        pb,_=projected_batch(o,b,output_hw,pixel_spacing_xy_mm,sigma_px);projected.append(masks(pb))
        cm=class_mask(m);logits=safe(o['df']['class_logits'],cm,'focal logits')
        target=torch.stack([safe(b[t+'_positive'],m[t+'_known_mask'],'focal target') for t in ['d','f']],1)
        raw=F.binary_cross_entropy_with_logits(logits,target,pos_weight=pos_weight,reduction='none');p=torch.sigmoid(logits);pt=p*target+(1-p)*(1-target)
        focal.append(mean_active((1-pt).pow(focal_gamma)*raw,cm))
        predicted=safe(o['lp']['p_normal_lps'],m['p_mask'],'P angle prediction');truth=safe(b['p_normal_lps'],m['p_mask'],'P angle target')
        a=plane_angle_to_target(predicted,truth)
        angle.append(mean_active(F.smooth_l1_loss(a,torch.zeros_like(a),reduction='none',beta=0.08726646259971647),m['p_mask']))
    pm=ma['p_mask']*mb['p_mask'];cm=class_mask(ma)*class_mask(mb);em=endpoint_mask(projected[0])*endpoint_mask(projected[1])
    normals=[normalize_torch(safe(o['lp']['p_normal_lps'],pm,'pair normal')) for o in [output_a,output_b]]
    dot=(normals[0]*normals[1]).sum(-1);sign=torch.where(dot<0,-1.,1.)
    q=[]
    for o,b,n in [(output_a,batch_a,normals[0]),(output_b,batch_b,normals[1])]:
        q.append(safe(o['lp']['p_offset_mm'],pm,'pair offset')+(n*safe(b['roi_center_lps_mm'],pm,'pair ROI center')).sum(-1))
    pair={'pair_normal':mean_active(1-dot.abs(),pm),'pair_global_offset_mm':mean_active(F.smooth_l1_loss(q[0],q[1]*sign,reduction='none',beta=.5),pm)}
    probs=[torch.sigmoid(safe(o['df']['class_logits'],cm,'pair logits')) for o in [output_a,output_b]]
    pair['pair_probability']=mean_active((probs[0]-probs[1]).square(),cm)
    channel=torch.stack([em[:,0],em[:,0],em[:,1],em[:,1]],1);lengths=[]
    for o,b in [(output_a,batch_a),(output_b,batch_b)]:
        xy=soft_argmax_2d(safe(o['df']['endpoint_logits'],channel,'pair endpoints'))
        spacing=safe(b['pixel_spacing_xy_mm'],ma['sample_eligible']*mb['sample_eligible'],'pair spacing')
        lengths.append(torch.stack([endpoint_length_mm(xy[:,:2],spacing),endpoint_length_mm(xy[:,2:],spacing)],1))
    pair['pair_length_mm']=mean_active((lengths[0]-lengths[1]).abs(),em)
    base=.5*sum(base);focal=.5*sum(focal);angle=.5*sum(angle)
    total=base+focal_weight*focal+p_angle_weight*angle+pair_normal_weight*pair['pair_normal']+pair_offset_weight*pair['pair_global_offset_mm']+pair_probability_weight*pair['pair_probability']+pair_length_weight*pair['pair_length_mm']
    return total,{'base':base.detach(),'focal_class':focal.detach(),'p_angle_rad':angle.detach(),**{k:v.detach() for k,v in pair.items()}}

def overlay_supervision(batch,rows,*,allowed_cases):
    """Explicit metadata handshake only. Caller supplies batch; no pixel loading."""
    if any(len(batch[k])!=len(rows) for k in ['case_id','tooth_fdi','copy_index']):raise UnconfirmedLineage('Supervision batch cardinality mismatch')
    keys=[(str(c),int(t),int(i)) for c,t,i in zip(batch['case_id'],batch['tooth_fdi'],batch['copy_index'])]
    expected=[(r['case_id'],int(r['tooth_fdi']),int(r['copy_index'])) for r in rows]
    if keys!=expected or len(keys)!=len(rows) or any(c not in allowed_cases for c,t,i in keys):raise UnconfirmedLineage('Supervision batch identity or own-training subset mismatch')
    result=dict(batch)
    for key in ['eligible','d_known_mask','f_known_mask','l_mask','p_mask','d_endpoint_mask','f_endpoint_mask']:
        target='sample_eligible' if key=='eligible' else key
        result[target]=torch.tensor([float(r[key]) for r in rows],dtype=torch.float32)
    masks(result)
    return result

class StrictLossBackend:
    """Loss functions are callable; no live runner/model methods are enabled."""
    def compute_loss(self,component,outputs,batch,**kwargs):
        functions={'detector':strict_detector_loss,'LP':strict_lp_loss,'DF':strict_df_loss,'joint':strict_joint_loss,'E2E':strict_e2e_loss}
        if component=='refined':return strict_refined_loss(outputs[0],outputs[1],batch[0],batch[1],**kwargs)
        if component not in functions:raise UnconfirmedLineage('Unknown component')
        return functions[component](outputs,batch,**kwargs)
    def train_epoch(self,*args,**kwargs):raise PermissionError('Training remains unauthorized; functional loss checks only')
