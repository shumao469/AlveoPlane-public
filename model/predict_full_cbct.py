"""Research full-volume adapter. No expert landmarks, fitting or view selector."""
from pathlib import Path
import json,argparse
import numpy as np
import torch
from predict_roi import ROOT,FrozenROIPredictor,file_sha
from cbct_dfn.poststep4_models import build_detector
from cbct_dfn.dicom_io import read_image
from cbct_dfn.image_only_cascade import predict_image_only

class ResearchFullCBCTPredictor:
    def __init__(self,device='cpu'):
        self.roi_predictor=FrozenROIPredictor(device)
        self.manifest=self.roi_predictor.manifest;self.device=self.roi_predictor.device
        self.detectors=[];self.configs=[]
        for f in range(5):
            path=ROOT/f'detectors/fold{f}_legacy_inference.pt'
            payload=torch.load(path,map_location='cpu',weights_only=True)
            if payload['fold']!=f or payload['patient_training_ancestry']!='UNPROVEN':
                raise RuntimeError('Detector source contract mismatch')
            config=payload['config'];self.configs.append(config)
            self.detectors.append(build_detector(config,path,self.device))

    @torch.inference_mode()
    def predict_image(self,image,fold=None):
        if image.GetDimension()!=3 or image.GetNumberOfComponentsPerPixel()!=1:
            raise ValueError('Expected a scalar 3D full-CBCT image with physical geometry')
        spacing=np.asarray(image.GetSpacing());direction=np.asarray(image.GetDirection()).reshape(3,3)
        if not np.isfinite(spacing).all() or (spacing<=0).any() or not np.isfinite(direction).all():
            raise ValueError('Invalid physical image geometry')
        if not np.allclose(direction.T@direction,np.eye(3),atol=1e-4) or abs(np.linalg.det(direction))<.99:
            raise ValueError('Image directions must form an orthonormal physical basis')
        if fold is not None and (isinstance(fold,bool) or int(fold)!=fold or int(fold) not in range(5)):
            raise ValueError('Fold must be 0..4')
        folds=list(range(5)) if fold is None else [int(fold)];components=[]
        for f in folds:
            rows=predict_image_only(image,detector=self.detectors[f],student=self.roi_predictor.models[f],
                detector_spec=self.configs[f]['detector'],roi_spec={'size_xyz':[80,80,112],'spacing_xyz_mm':[.3,.3,.3]},
                mpr_spec={'pixel_spacing_xy_mm':[.15,.15]},device=self.device,plane_symmetry_tta=False)
            if len(rows)!=12 or rows.tooth_fdi.nunique()!=12:raise RuntimeError('Expected all12 tooth slots')
            for r in rows.to_dict('records'):r['fold']=f;components.append(r)
        per=[]
        for fdi in sorted({r['tooth_fdi'] for r in components}):
            rr=[r for r in components if r['tooth_fdi']==fdi]
            values={k:float(np.mean([r[k] for r in rr])) for k in ['D_pred_length_mm','F_pred_length_mm','D_aux_probability','F_probability']}
            if not all(np.isfinite(v) for v in values.values()):raise RuntimeError('Nonfinite prediction')
            points=np.array([[r[f'anchor_{ax}_lps_mm'] for ax in 'xyz'] for r in rr])
            per.append({'tooth_fdi':int(fdi),**values,'D_pred':int(values['D_pred_length_mm']>2.),'F_pred':int(values['F_probability']>=.5),
                'mean_detector_anchor_lps_mm':points.mean(0).tolist(),'between_fold_anchor_std_lps_mm':points.std(0).tolist(),
                'minimum_component_roi_std':min(r['roi_std'] for r in rr),'research_predictions_require_review':True})
        return {'model_id':self.manifest['model_id'],'scope':'EXPERIMENTAL_FULL_CBCT; performance not certified for autonomous clinical use',
            'manual_L_P_D_F_inputs':False,'detector_patient_training_ancestry':'UNPROVEN','folds':folds,
            'aggregation':'single fold' if fold is not None else 'fixed mean of5 detector/student pairs',
            'defaults':'unchanged soft endpoint expectation;raw predicted plane;no sign TTA;D>2mm,F>=0.5',
            'known_limitations':['Automatic world-window placement loses D performance on G01.',
                'Missing teeth and detector FOV failures are not automatically adjudicated.',
                'Only12anterior tooth slots;no root-length ratio or surgical ground-truth claim.',
                'No new G04 full-volume external evaluation has been performed.'],
            'teeth':per,'per_fold':components}

    def predict_file(self,path,fold=None):
        path=Path(path)
        if not path.is_file():raise ValueError('Supply a scalar3D CBCT image file, e.g. NIfTI/NRRD, with verified source geometry')
        result=self.predict_image(read_image(path),fold)
        result['input_sha256']=file_sha(path);return result

def main():
    p=argparse.ArgumentParser();p.add_argument('--image',required=True);p.add_argument('--output-json',required=True)
    p.add_argument('--device',default='cpu');p.add_argument('--fold',type=int,choices=range(5));a=p.parse_args()
    result=ResearchFullCBCTPredictor(a.device).predict_file(a.image,a.fold)
    with Path(a.output_json).open('x',encoding='utf-8') as f:json.dump(result,f,indent=2)
    print('Research predictions saved: '+a.output_json)
if __name__=='__main__':main()
