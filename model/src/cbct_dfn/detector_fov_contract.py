"""Deterministic image-geometry-only detector field-of-view contract."""
from __future__ import annotations
import numpy as np

def covering_detector_size_xyz(image_size_xyz,image_spacing_xyz_mm,detector_spacing_mm,minimum_size_xyz,*,stride=16):
    size=np.asarray(image_size_xyz,dtype=float);sp=np.asarray(image_spacing_xyz_mm,dtype=float);minimum=np.asarray(minimum_size_xyz,dtype=int)
    if size.shape!=(3,) or sp.shape!=(3,) or minimum.shape!=(3,) or not np.isfinite(size).all() or not np.isfinite(sp).all() or np.any(size<1) or np.any(sp<=0) or detector_spacing_mm<=0 or stride<1:raise ValueError('Invalid physical FOV contract')
    # Match resample_isotropic's rounded size, then pad; do not crop any resampled voxel.
    resampled=np.maximum(np.round(size*sp/float(detector_spacing_mm)).astype(int),1)
    result=np.ceil(np.maximum(resampled,minimum)/stride).astype(int)*stride
    return tuple(int(x) for x in result)
