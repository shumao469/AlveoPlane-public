"""Route full-FOV inference only where a detector peak support is cropped."""
import numpy as np

def truncated_peak_support(peak_xyz,size_xyz,resampled_source_size_xyz,gaussian_sigma_vox):
    peak=np.asarray(peak_xyz,dtype=float);size=np.asarray(size_xyz,dtype=float);source=np.asarray(resampled_source_size_xyz,dtype=float)
    if peak.shape[-1]!=3 or size.shape!=(3,) or source.shape!=(3,) or gaussian_sigma_vox<=0:raise ValueError('Invalid peak/FOV geometry')
    clipped_axes=source>size
    distance=np.minimum(peak,size-1-peak)
    # Three sigma is taken from the existing detector target Gaussian, never fitted to D/F.
    flags=np.any((distance<=3*float(gaussian_sigma_vox))&clipped_axes,axis=-1)
    return flags,distance
