"""Add physical endpoints to existing predictions using the same frozen model."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from predict_full_cbct import ResearchFullCBCTPredictor
from cbct_dfn.dicom_io import read_image, estimate_background_value
from cbct_dfn.preprocess import prepare_tooth_roi
from cbct_dfn.shared_e2e_inference_v2_20260810 import forward_batch

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--image',required=True);p.add_argument('--predictions',required=True)
    p.add_argument('--output',required=True);p.add_argument('--device',default='cuda:1')
    a=p.parse_args()
    from predict_full_cbct import file_sha
    data=json.loads(Path(a.predictions).read_text(encoding='utf-8'))
    if data['input_sha256']!=file_sha(a.image): raise ValueError('Image hash mismatch')
    image=read_image(a.image); bg=estimate_background_value(image)
    predictor=ResearchFullCBCTPredictor(a.device);device=predictor.device
    half=torch.tensor([[11.85,11.85,16.65]],device=device)
    spacing=torch.tensor([[.15,.15]],device=device)
    with torch.inference_mode():
        for row in data['per_fold']:
            center=np.array([row['anchor_'+axis+'_lps_mm'] for axis in 'xyz'])
            roi,_=prepare_tooth_roi(image,center,(80,80,112),(.3,.3,.3),background_value=bg)
            batch={'image':torch.from_numpy(np.ascontiguousarray(roi.image_zyx)).unsqueeze(0).float().to(device),
                   'roi_half_extent_mm_xyz':half,'pixel_spacing_xy_mm':spacing}
            out=forward_batch(predictor.roi_predictor.models[row['fold']],batch,mode='deploy')
            xy=out['coords_xy_px'][0].cpu().numpy()
            c=np.array([row['MPR_center_lps_mm_'+s] for s in 'xyz'])
            u=np.array([row['MPR_u_lps_'+s] for s in 'xyz']);v=np.array([row['MPR_v_lps_'+s] for s in 'xyz'])
            points=c+(xy[:,0,None]-63.5)*.15*u+(xy[:,1,None]-95.5)*.15*v
            for task,idx in [('D',0),('F',2)]:
                length=float(np.linalg.norm(points[idx+1]-points[idx]))
                if abs(length-row[task+'_pred_length_mm'])>1e-3: raise ValueError('Endpoint replay mismatch')
                row[task+'_endpoints_lps_mm']=points[idx:idx+2].tolist()
    with Path(a.output).open('x',encoding='utf-8') as f: json.dump(data,f,indent=2,allow_nan=False)
if __name__=='__main__': main()
