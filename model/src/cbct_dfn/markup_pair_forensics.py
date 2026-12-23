"""Read-only forensic geometry for source Line/Plane pairs.

File names and session control-point labels are separate evidence. No nearest
plane, serial-name or distance rule can assign a clinical FDI automatically.
"""
import numpy as np

def _vector(value,size):
    x=np.asarray(value,dtype=float)
    if x.shape!=(size,) or not np.isfinite(x).all():raise ValueError('Invalid finite geometric vector')
    return x

def _lps_flip(node):
    coord=node.get('coordinateSystem')
    if coord not in {'LPS','RAS'} or node.get('coordinateUnits')!='mm':raise ValueError('Explicit LPS/RAS millimetres required')
    return np.diag([-1.,-1.,1.]) if coord=='RAS' else np.eye(3)

def source_line_points(node):
    if node.get('type')!='Line':raise ValueError('Expected original Line')
    points=node.get('controlPoints',[])
    if len(points)!=2 or any(p.get('positionStatus')!='defined' for p in points):raise ValueError('Two explicitly defined original points required')
    flip=_lps_flip(node);return np.stack([flip@_vector(p['position'],3) for p in points])

def source_plane_geometry(node):
    if node.get('type')!='Plane':raise ValueError('Expected original Plane')
    flip=_lps_flip(node);c=flip@_vector(node['center'],3);n=flip@_vector(node['normal'],3)
    if np.linalg.norm(n)<1e-12:raise ValueError('Degenerate plane normal')
    n/=np.linalg.norm(n);diagnostics={}
    if 'baseToNode' in node and 'objectToBase' in node:
        b=_vector(node['baseToNode'],16).reshape(4,4);o=_vector(node['objectToBase'],16).reshape(4,4)
        if not np.allclose(b[3],[0,0,0,1]) or not np.allclose(o[3],[0,0,0,1]):raise ValueError('Invalid homogeneous transform')
        t=b@o;mc=flip@t[:3,3];mn=flip@np.linalg.solve(t[:3,:3].T,np.array([0.,0.,1.]));mn/=np.linalg.norm(mn)
        diagnostics={'matrix_center_vs_stored_mm':float(np.linalg.norm(mc-c)),'matrix_normal_vs_stored_sign_invariant_deg':float(np.degrees(np.arccos(np.clip(abs(mn@n),0,1)))),'matrix_linear_orthogonality_error':float(np.abs(t[:3,:3].T@t[:3,:3]-np.eye(3)).max()),'matrix_determinant':float(np.linalg.det(t[:3,:3]))}
    return c,n,diagnostics

def audit_source_pair(line_node,plane_node,*,existing_qc_distance_mm=.5):
    d=source_line_points(line_node);c,n,extra=source_plane_geometry(plane_node);signed=(d-c)@n;projected=d-signed[:,None]*n
    return {'D_points_original_LPS_mm':d.tolist(),'P_point_original_LPS_mm':c.tolist(),'P_normal_LPS':n.tolist(),'signed_D_endpoint_distance_to_P_mm':signed.tolist(),'max_abs_D_endpoint_distance_to_P_mm':float(abs(signed).max()),'D_midpoint_signed_distance_to_P_mm':float(signed.mean()),'D_chord_mm':float(np.linalg.norm(d[1]-d[0])),'D_projection_chord_mm':float(np.linalg.norm(projected[1]-projected[0])),'display_only_projected_points_LPS_mm':projected.tolist(),'projection_is_anatomical_correction':False,'existing_qc_distance_mm':existing_qc_distance_mm,'geometry_review_required':bool(abs(signed).max()>existing_qc_distance_mm),'automatic_FDI_assignment_allowed':False,'automatic_annotation_repair_allowed':False,**extra}
