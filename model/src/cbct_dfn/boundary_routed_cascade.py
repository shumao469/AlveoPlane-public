"""Opt-in boundary-routed FOV experiment; the historical default is preserved."""
import numpy as np
import torch
from cbct_dfn.image_only_cascade import predict_image_only
from cbct_dfn.detector_fov_contract import covering_detector_size_xyz
from cbct_dfn.detector_boundary_qc import truncated_peak_support
from cbct_dfn.constants import ANTERIOR_FDI

class _PeakCapture(torch.nn.Module):
    def __init__(self,detector):super().__init__();self.detector=detector;self.peak_xyz=None
    def forward(self,image):
        logits=self.detector(image);indices=logits.float().flatten(2).argmax(-1)[0];w=logits.shape[-1];h=logits.shape[-2];self.peak_xyz=torch.stack([indices%w,(indices//w)%h,indices//(w*h)],-1).cpu().numpy();return logits

@torch.no_grad()
def predict_boundary_routed(image,*,detector,student,detector_spec,roi_spec,mpr_spec,device,enable_expansion=True):
    capture=_PeakCapture(detector)
    baseline=predict_image_only(image,detector=capture,student=student,detector_spec=detector_spec,roi_spec=roi_spec,mpr_spec=mpr_spec,device=device,plane_symmetry_tta=True)
    if capture.peak_xyz is None:raise ValueError('Missing detector peak geometry')
    source=np.maximum(np.round(np.asarray(image.GetSize())*np.asarray(image.GetSpacing())/float(detector_spec['spacing_mm'])).astype(int),1)
    route,_=truncated_peak_support(capture.peak_xyz,detector_spec['size_xyz'],source,detector_spec['gaussian_sigma_vox'])
    baseline=baseline.set_index('tooth_fdi').loc[list(ANTERIOR_FDI)].copy()
    if enable_expansion and route.any():
        full_spec=dict(detector_spec);full_spec['size_xyz']=covering_detector_size_xyz(image.GetSize(),image.GetSpacing(),detector_spec['spacing_mm'],detector_spec['size_xyz']);full=predict_image_only(image,detector=detector,student=student,detector_spec=full_spec,roi_spec=roi_spec,mpr_spec=mpr_spec,device=device,plane_symmetry_tta=True).set_index('tooth_fdi')
        for i,fdi in enumerate(ANTERIOR_FDI):
            if route[i]:baseline.loc[fdi]=full.loc[fdi]
    baseline['detector_peak_support_truncated']=route
    baseline['route_to_full_FOV']=route if enable_expansion else np.zeros_like(route)
    for i,axis in enumerate('xyz'):baseline[f'checkpoint_peak_{axis}_vox']=capture.peak_xyz[:,i]
    baseline['FOV_contract']='experimental_boundary_support_3sigma' if enable_expansion else 'checkpoint_with_boundary_QC'
    return baseline.reset_index()
