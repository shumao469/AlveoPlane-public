"""Validation for a research prediction JSON; no Slicer dependency."""
import hashlib
import json
import math
from pathlib import Path

FDI = {11, 12, 13, 21, 22, 23, 31, 32, 33, 41, 42, 43}

def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()

def read_bound_predictions(prediction_path, image_path):
    """Require exact source bytes: matching geometry alone is not identity."""
    data = json.loads(Path(prediction_path).read_text(encoding='utf-8'))
    digest = data.get('input_sha256', '')
    if len(digest) != 64 or sha256(image_path).lower() != digest.lower():
        raise ValueError('Input SHA-256 mismatch: load the exact image used for inference.')
    if data.get('model_id') != 'CBCT_2P5D_DF_RESEARCH_v1_1_20261022':
        raise ValueError('Unsupported or missing model identity.')
    records = data.get('teeth')
    if not isinstance(records, list) or {r.get('tooth_fdi') for r in records} != FDI or len(records) != 12:
        raise ValueError('Expected exactly 12 distinct anterior FDI slots.')
    for r in records:
        a = r.get('mean_detector_anchor_lps_mm')
        if not isinstance(a, list) or len(a) != 3 or not all(isinstance(x, (int,float)) and math.isfinite(x) for x in a):
            raise ValueError('Invalid detector anchor coordinates.')
        for k in ('D_pred_length_mm', 'F_pred_length_mm', 'F_probability'):
            if not isinstance(r.get(k), (int,float)) or not math.isfinite(r[k]):
                raise ValueError('Invalid prediction value: ' + k)
        if not (0 <= r['F_probability'] <= 1) or min(r['D_pred_length_mm'],r['F_pred_length_mm']) < 0:
            raise ValueError('Prediction values outside their permitted range.')
    return data

def lps_to_ras(v):
    return [-float(v[0]), -float(v[1]), float(v[2])]

def single_fold_plane(data, tooth, fold):
    rows = [r for r in data.get('per_fold', []) if r.get('tooth_fdi') == tooth and r.get('fold') == fold]
    if len(rows) != 1:
        raise ValueError('No unique stored plane for this FDI and fold.')
    row = rows[0]
    def vector(prefix):
        try:
            x = [float(row[prefix + '_' + axis]) for axis in 'xyz']
        except (KeyError, TypeError, ValueError):
            raise ValueError('Stored plane frame is incomplete.')
        if not all(math.isfinite(v) for v in x):
            raise ValueError('Stored plane frame is nonfinite.')
        return x
    center = vector('MPR_center_lps_mm')
    n = vector('P_normal_lps')
    u = vector('MPR_u_lps')
    nn = math.sqrt(sum(v*v for v in n)); un = math.sqrt(sum(v*v for v in u))
    if nn < 1e-6 or un < 1e-6:
        raise ValueError('Stored plane vectors are degenerate.')
    n=[v/nn for v in n]; u=[v/un for v in u]
    if abs(sum(a*b for a,b in zip(n,u))) > 1e-3:
        raise ValueError('Stored plane axes are not orthogonal.')
    return lps_to_ras(center),lps_to_ras(n),lps_to_ras(u)
