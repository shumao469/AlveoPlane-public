"""Synthetic integration smoke test, invoked by Slicer with --python-script."""
import json
import os
import sys
import traceback
import tempfile
import vtk
import slicer
import SimpleITK as sitk
import numpy as np

module_path = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, module_path)
from review_contract import FDI, sha256, read_bound_predictions, lps_to_ras
from AlveoPlaneReview import AlveoPlaneReviewWidget
report = {'synthetic': True, 'status': 'FAILED', 'checks': []}
try:
    work = tempfile.mkdtemp(prefix='alveoplane_slicer_test_')
    img_path = os.path.join(work, 'synthetic.nrrd')
    json_path = os.path.join(work, 'predictions.json')
    sitk.WriteImage(sitk.GetImageFromArray(np.zeros((8, 8, 8), dtype=np.int16)), img_path)
    data = {'model_id':'CBCT_2P5D_DF_RESEARCH_v1_1_20261022', 'input_sha256':sha256(img_path),
            'teeth':[{'tooth_fdi':f, 'mean_detector_anchor_lps_mm':[1.0,2.0,3.0],
                      'D_pred_length_mm':1.0, 'F_pred_length_mm':0.5, 'F_probability':0.2} for f in sorted(FDI)]}
    with open(json_path,'w') as f: json.dump(data,f)
    assert len(read_bound_predictions(json_path, img_path)['teeth']) == 12
    assert lps_to_ras([1,2,3]) == [-1,-2,3]
    data['input_sha256'] = '0'*64
    with open(json_path,'w') as f: json.dump(data,f)
    try:
        read_bound_predictions(json_path, img_path)
        raise AssertionError('Unbound data was accepted')
    except ValueError:
        report['checks'].append('mismatched SHA blocked')
    data['input_sha256'] = sha256(img_path)
    with open(json_path,'w') as f: json.dump(data,f)
    volume = slicer.util.loadVolume(img_path)
    assert volume
    errors = []
    slicer.util.errorDisplay = lambda message, **kwargs: errors.append(str(message))
    w = AlveoPlaneReviewWidget()
    w.setup()
    w.volume.setCurrentNode(volume)
    w.jsonPath.currentPath = json_path
    w.showResults()
    assert not errors, errors
    marker = slicer.util.getNode('AlveoPlane_predicted_anchors')
    assert marker.GetNumberOfControlPoints() == 12
    v=[0,0,0]
    marker.GetNthControlPointPositionWorld(0,v)
    assert list(v)==[-1.0,-2.0,3.0], v
    assert marker.GetLocked()
    report['checks'].extend(['12 FDI markers','LPS to RAS','locked predicted anchors'])
    report['status'] = 'PASS'
except Exception:
    report['error'] = traceback.format_exc()
path = os.environ['ALVEOPLANE_SMOKE_REPORT']
with open(path,'w',encoding='utf-8') as f: json.dump(report,f,indent=2)
print(json.dumps(report))
slicer.util.exit(0 if report['status']=='PASS' else 1)
