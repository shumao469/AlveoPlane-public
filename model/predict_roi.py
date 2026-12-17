"""Frozen five-fold conditional2.5D ROI predictor. No fitting or calibration."""
from pathlib import Path
import sys,json,hashlib,argparse
import numpy as np
import torch
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'src'))
from cbct_dfn.models import LPPlaneModel,DFMPRModel
from cbct_dfn.advanced_models import LPDFEndToEndModel,MPRSpec
from cbct_dfn.shared_e2e_inference_v2_20260810 import forward_batch,configure_runtime
def file_sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()
class FrozenROIPredictor:
    def __init__(self,device='cpu'):
        self.manifest=json.loads((ROOT/'MODEL_MANIFEST.json').read_text());self.device=torch.device(device)
        for rel,h in self.manifest['frozen_files'].items():
            if file_sha(ROOT/rel)!=h:raise RuntimeError('Release file SHA mismatch: '+rel)
        configure_runtime(seed=20261022,deterministic=True,disable_tf32=True);torch.set_num_threads(4)
        self.models=[]
        for f in range(5):
            payload=torch.load(ROOT/f'weights/fold{f}_epoch80_inference.pt',map_location='cpu',weights_only=True)
            if payload['fold']!=f or payload['epoch']!=80:raise RuntimeError('Wrong final model')
            model=LPDFEndToEndModel(LPPlaneModel(base=24,embedding_dim=256,max_offset_mm=12.),DFMPRModel(base=32),MPRSpec()).to(self.device)
            model.load_state_dict(payload['model'],strict=True);model.eval();self.models.append(model)
    @torch.inference_mode()
    def predict_arrays(self,image,half,pixel):
        image=np.asarray(image,dtype=np.float32);half=np.asarray(half,dtype=np.float32);pixel=np.asarray(pixel,dtype=np.float32)
        if image.shape!=(1,112,80,80) or not np.isfinite(image).all():raise ValueError('Expected finite float32 image CZYX1x112x80x80')
        if image.min()<0 or image.max()>1:raise ValueError('Input must use locked percentile normalization to[0,1]')
        if half.shape!=(3,) or not np.allclose(half,[11.85,11.85,16.65],atol=1e-4):raise ValueError('Wrong ROI physical half extent')
        if pixel.shape!=(2,) or not np.allclose(pixel,[.15,.15],atol=1e-6):raise ValueError('Wrong MPR pixel spacing')
        batch={k:torch.as_tensor(v.copy(),device=self.device).unsqueeze(0) for k,v in [('image',image),('roi_half_extent_mm_xyz',half),('pixel_spacing_xy_mm',pixel)]}
        per=[]
        for fold,model in enumerate(self.models):
            r=forward_batch(model,batch,mode='deploy',deploy_plane_symmetry_tta=False)
            v={k:float(r[k][0]) for k in ['D_pred_length_mm','F_pred_length_mm','D_aux_probability','F_probability']}
            if not all(np.isfinite(x) for x in v.values()):raise RuntimeError('Nonfinite prediction')
            per.append({'fold':fold,**v})
        result={k:float(np.mean([r[k] for r in per])) for k in per[0] if k!='fold'}
        result.update(D_pred=int(result['D_pred_length_mm']>2.),F_pred=int(result['F_probability']>=.5),
            model_id=self.manifest['model_id'],ensemble='fixed_arithmetic_mean_of5_final_models',per_fold=per)
        return result
    def predict_npz(self,path):
        with np.load(path,allow_pickle=False) as z:return self.predict_arrays(z['image'],z['roi_half_extent_mm_xyz'],z['pixel_spacing_xy_mm'])
def main():
    p=argparse.ArgumentParser();p.add_argument('--input-npz',required=True);p.add_argument('--output-json',required=True);p.add_argument('--device',default='cpu');a=p.parse_args()
    result=FrozenROIPredictor(a.device).predict_npz(a.input_npz)
    with Path(a.output_json).open('x') as f:json.dump(result,f,indent=2)
    print('Prediction written to '+a.output_json)
if __name__=='__main__':main()
