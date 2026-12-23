"""LPS/XYZ coordinate checks only. No resampling, network or anatomical relabelling."""
import numpy as np
from .strict_oof_runtime import UnconfirmedLineage

MM_TOL=1e-4
UNIT_TOL=1e-5
def finite_array(value,shape,name):
    a=np.asarray(value,float)
    if a.shape!=shape or not np.isfinite(a).all():
        raise UnconfirmedLineage('Nonfinite or invalid shape: '+name)
    return a

def frame(size,spacing,origin,direction):
    size=finite_array(size,(3,),'size_xyz')
    if np.any(size!=np.floor(size)):raise UnconfirmedLineage('Nonintegral frame size')
    size=size.astype(int);spacing=np.asarray(spacing,float);origin=np.asarray(origin,float);direction=np.asarray(direction,float).reshape(3,3)
    if size.shape!=(3,) or spacing.shape!=(3,) or origin.shape!=(3,) or np.any(size<2) or np.any(spacing<=0):raise UnconfirmedLineage('Invalid XYZ frame size/spacing')
    if not all(np.isfinite(x).all() for x in [spacing,origin,direction]):raise UnconfirmedLineage('Nonfinite physical frame')
    if not np.allclose(direction.T@direction,np.eye(3),atol=UNIT_TOL,rtol=0):raise UnconfirmedLineage('Nonorthogonal direction matrix')
    return {'size_xyz':size.tolist(),'spacing_xyz_mm':spacing.tolist(),'origin_lps_mm':origin.tolist(),'direction':direction.tolist()}

def world_to_index(points,g):
    return ((np.asarray(points,float)-g['origin_lps_mm'])@np.linalg.inv(g['direction']).T)/g['spacing_xyz_mm']
def index_to_world(points,g):
    return np.asarray(g['origin_lps_mm'])+(np.asarray(points,float)*g['spacing_xyz_mm'])@np.asarray(g['direction']).T
def norm_to_world(points,g):
    idx=(np.asarray(points,float)+1)*(np.asarray(g['size_xyz'])-1)/2
    return index_to_world(idx,g)
def world_to_norm(points,g):return 2*world_to_index(points,g)/(np.asarray(g['size_xyz'])-1)-1

def detector_frame(source):
    # Exact current producer: np.round -> floor center-crop/pad; fixed1mm/160^3.
    resampled=np.maximum(np.round(np.asarray(source['size_xyz'])*source['spacing_xyz_mm']).astype(int),1)
    start=np.floor((resampled-160)/2).astype(int)
    origin=np.asarray(source['origin_lps_mm'])+np.asarray(source['direction'])@start
    return frame([160]*3,[1.]*3,origin,source['direction'])

def detector_target(anchor,g,*,eligible=True):
    if not eligible:return {'center_supervision_mask':0,'inside_center':False,'inside_full_gaussian_support':False,'index_xyz':None}
    anchor=np.asarray(anchor,float)
    if anchor.shape!=(3,) or not np.isfinite(anchor).all():raise UnconfirmedLineage('Known anchor is not finite LPS point')
    idx=world_to_index(anchor,g);size=np.asarray(g['size_xyz'])
    inside=bool(np.all(idx>=0) and np.all(idx<=size-1))
    full=bool(np.all(idx>=6) and np.all(idx<=size-1-6))
    return {'index_xyz':idx.tolist(),'inside_center':inside,'inside_full_gaussian_support':full,'center_supervision_mask':int(inside),
        'target_semantics':'HISTORICAL_D_MIDPOINT_PROXY_NOT_ANATOMICAL_REFERENCE'}

def roi_frame(center,size,spacing,half):
    center=np.asarray(center,float);spacing=np.asarray(spacing,float);half=np.asarray(half,float)
    expected=(np.asarray(size)-1)*spacing/2
    if center.shape!=(3,) or half.shape!=(3,) or not np.isfinite(center).all() or not np.allclose(expected,half,atol=MM_TOL,rtol=0):
        raise UnconfirmedLineage('ROI center/half extent or XYZ shape mismatch')
    return frame(size,spacing,center-expected,np.eye(3))

def check_e2e_targets(data,size,rawD,rawF,rawPpoint,rawPnormal):
    g=roi_frame(data['roi_center_lps_mm'],size,data['roi_spacing_xyz_mm'],data['roi_half_extent_mm_xyz'])
    dn=np.asarray(data['d_endpoints_norm'],float);d=finite_array(rawD,(2,3),'physical D endpoints')
    rawPpoint=finite_array(rawPpoint,(3,),'physical P point')
    if dn.shape!=(2,3) or not np.isfinite(dn).all():raise UnconfirmedLineage('D target normalized XYZ schema mismatch')
    derr=float(np.max(np.abs(norm_to_world(dn,g)-d)))
    if derr>MM_TOL:raise UnconfirmedLineage('D physical/normalized ROI mismatch')
    if bool(float(data['d_endpoint_mask']))!=bool(np.all(np.abs(dn)<=1.05)):raise UnconfirmedLineage('Legacy D ROI mask mismatch')
    ferr=None
    if float(data['f_endpoint_mask'])>0:
        if rawF is None:raise UnconfirmedLineage('F mask present without physical targets')
        fn=finite_array(data['f_endpoints_norm'],(2,3),'normalized F endpoints')
        rawF=finite_array(rawF,(2,3),'physical F endpoints')
        ferr=float(np.max(np.abs(norm_to_world(fn,g)-rawF)))
        if ferr>MM_TOL:raise UnconfirmedLineage('F physical/normalized ROI mismatch')
    normal=np.asarray(data['p_normal_lps'],float);rnormal=finite_array(rawPnormal,(3,),'physical P normal')
    if np.linalg.norm(rnormal)<=UNIT_TOL:raise UnconfirmedLineage('Zero physical P normal')
    if normal.shape!=(3,) or not np.isfinite(normal).all() or abs(np.linalg.norm(normal)-1)>UNIT_TOL:raise UnconfirmedLineage('P unit-normal schema mismatch')
    n=normal/np.linalg.norm(normal);rn=rnormal/np.linalg.norm(rnormal)
    if 1-abs(float(n@rn))>UNIT_TOL:raise UnconfirmedLineage('P physical normal does not match reference plane')
    expected=float(n@(np.asarray(rawPpoint)-data['roi_center_lps_mm']));stored=float(data['p_offset_mm'])
    if not np.isfinite(stored):raise UnconfirmedLineage('Nonfinite P offset')
    error=abs(expected-stored)
    if error>MM_TOL:raise UnconfirmedLineage('Signed P offset relative to ROI center mismatch')
    center=np.asarray(data['roi_center_lps_mm']);signpair=float(np.max(np.abs(center+n*stored-(center+(-n)*(-stored)))))
    roundtrip=float(np.max(np.abs(world_to_norm(norm_to_world(dn,g),g)-dn)))
    if roundtrip>1e-5:raise UnconfirmedLineage('align_corners normalized XYZ roundtrip mismatch')
    return {'roi_frame':g,'D_target_error_mm':derr,'F_target_error_mm':ferr,'P_offset_error_mm':error,
        'paired_sign_plane_error_mm':signpair,'normalized_roundtrip_error':roundtrip,
        'strict_D_inside_ROI':bool(np.all(np.abs(dn)<=1)),
        'raw_D_to_P_distance_mm':float(np.max(np.abs((d-rawPpoint)@rn))),
        'pixel_content_correspondence_verified':False,'actual_autoROI_ready':False}

def check_mpr_targets(data,rawD,rawF):
    c,u,v,n=[finite_array(data[k],(3,),k) for k in ['plane_center_lps_mm','plane_u_lps','plane_v_lps','plane_normal_lps']]
    basis=np.stack([u,v,n]);spacing=finite_array(data['pixel_spacing_xy_mm'],(2,),'MPR pixel spacing')
    if np.any(spacing<=0):raise UnconfirmedLineage('Invalid MPR pixel spacing')
    if not np.allclose(basis@basis.T,np.eye(3),atol=UNIT_TOL,rtol=0):raise UnconfirmedLineage('MPR u/v/n basis is not orthonormal')
    shape=data['_image_shape'];h,w=shape[1:]
    def check(points,xy):
        xy=finite_array(xy,(2,2),'MPR XY targets');p=finite_array(points,(2,3),'MPR physical targets')
        expected=np.stack([(p-c)@u/spacing[0]+(w-1)/2,(p-c)@v/spacing[1]+(h-1)/2],axis=-1)
        err=float(np.max(np.abs(expected-xy))*np.max(spacing))
        if err>MM_TOL:raise UnconfirmedLineage('Physical/MPR XY target mismatch')
        back=c+(xy[:,0]-(w-1)/2)[:,None]*spacing[0]*u+(xy[:,1]-(h-1)/2)[:,None]*spacing[1]*v
        projection=p-((p-c)@n)[:,None]*n
        if np.max(np.abs(back-projection))>MM_TOL:raise UnconfirmedLineage('MPR inverse-projection mismatch')
        return err
    de=check(rawD,data['d_endpoints_xy']);fe=None
    if float(data['f_endpoint_mask'])>0:
        if rawF is None:raise UnconfirmedLineage('F MPR supervision without physical reference')
        fe=check(rawF,data['f_endpoints_xy'])
    return {'D_projection_error_mm':de,'F_projection_error_mm':fe,'offplane_is_not_automatically_snapped':True,
        'MPR_pixels_generated':False,'actual_autoROI_ready':False}
