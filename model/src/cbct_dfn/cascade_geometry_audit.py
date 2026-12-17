"""Truth-free physical geometry diagnostics for the image-only cascade."""
from __future__ import annotations
import numpy as np
import torch
from cbct_dfn.geometry import make_mpr_grid_normalized

@torch.no_grad()
def sampling_geometry_fields(model, result, roi_center_lps_mm, half_extent_mm_xyz):
    """Report the whole MPR frame, since a physical plane has no unique center.

    These measurements have no fitted cutoffs and do not establish clinical QC.
    Fractions count samples outside the ROI before grid_sample border padding.
    """
    geo=result['output']['geometry'];half=half_extent_mm_xyz
    spec=model.mpr_spec;center=geo['sample_center_norm'];normal=geo['sample_normal'];long=geo['sample_longitudinal_mm']
    grid=make_mpr_grid_normalized(center_xyz_norm=center,normal_xyz=normal,longitudinal_xyz=long,offsets_mm=half.new_tensor(spec.offsets_mm).view(1,-1).expand(len(half),-1),output_hw=spec.output_hw,roi_half_extent_mm_xyz=half,mpr_half_width_mm=half.new_tensor(spec.half_width_mm),mpr_half_height_mm=half.new_tensor(spec.half_height_mm))
    if not torch.isfinite(grid).all():raise ValueError('Nonfinite MPR sampling grid')
    origin=np.asarray(roi_center_lps_mm,dtype=float).reshape(3)
    vectors={'P_normal_lps':normal[0],'MPR_center_lps_mm':geo['sample_center_mm'][0]+half.new_tensor(origin),'MPR_u_lps':geo['sample_u'][0],'MPR_v_lps':geo['sample_v'][0],'L_direction_mm':long[0]}
    fields={f'{name}_{axis}':float(vec[i]) for name,vec in vectors.items() for i,axis in enumerate('xyz')}
    fields.update(P_offset_from_ROI_center_mm=float(geo['sample_offset_mm'][0]),MPR_outside_ROI_fraction=float((grid[0].abs()>1).any(-1).float().mean()),MPR_max_abs_normalized_coordinate=float(grid[0].abs().max()))
    if not all(np.isfinite(x) for x in fields.values()):raise ValueError('Nonfinite physical geometry')
    return fields
