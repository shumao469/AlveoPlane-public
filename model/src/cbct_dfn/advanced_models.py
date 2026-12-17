from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from .geometry import normalize_torch, sample_three_plane_mpr
from .models import ConvBlock3D, DFMPRModel, LPPlaneModel, Up3D, _groups


@dataclass(frozen=True)
class MPRSpec:
    output_hw: tuple[int, int] = (192, 128)
    pixel_spacing_xy_mm: tuple[float, float] = (0.15, 0.15)
    offsets_mm: tuple[float, float, float] = (-0.2, 0.0, 0.2)

    @property
    def half_width_mm(self) -> float:
        h, w = self.output_hw
        sx, _ = self.pixel_spacing_xy_mm
        return (w - 1) * sx / 2.0

    @property
    def half_height_mm(self) -> float:
        h, _ = self.output_hw
        _, sy = self.pixel_spacing_xy_mm
        return (h - 1) * sy / 2.0


def _align_normal_sign(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Align the sign of pred to target because a plane normal is sign ambiguous."""
    sign = torch.where(
        (pred * target).sum(-1, keepdim=True) < 0,
        pred.new_tensor(-1.0),
        pred.new_tensor(1.0),
    )
    return pred * sign


def inplane_basis_torch(
    normal_xyz: torch.Tensor,
    longitudinal_xyz: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Create an orthonormal MPR basis (u, v, n).

    v follows the coronal-to-apical longitudinal direction projected onto P;
    u is the transverse direction. Inputs and outputs are in the axis-aligned
    ROI/LPS basis.
    """
    n = normalize_torch(normal_xyz)
    projected = longitudinal_xyz - (longitudinal_xyz * n).sum(-1, keepdim=True) * n

    axes = torch.eye(3, device=n.device, dtype=n.dtype)
    least_parallel = axes[torch.argmin(torch.abs(n @ axes.T), dim=-1)]
    fallback = least_parallel - (least_parallel * n).sum(-1, keepdim=True) * n
    projected = torch.where(projected.norm(dim=-1, keepdim=True) < 1e-5, fallback, projected)

    v = normalize_torch(projected)
    u = normalize_torch(torch.cross(v, n, dim=-1))
    v = normalize_torch(torch.cross(n, u, dim=-1))
    return u, v, n


class TeacherForcedLPDFModel(nn.Module):
    """Step 3: jointly fine-tune pretrained LP and DF branches using GT MPRs."""

    def __init__(self, lp_model: LPPlaneModel, df_model: DFMPRModel):
        super().__init__()
        self.lp_model = lp_model
        self.df_model = df_model

    def forward(self, roi_image: torch.Tensor, mpr_image: torch.Tensor) -> dict[str, Any]:
        return {
            "lp": self.lp_model(roi_image),
            "df": self.df_model(mpr_image),
        }


class LPDFEndToEndModel(nn.Module):
    """
    Step 4: LP prediction -> differentiable MPR -> D/F prediction.

    The ROI is axis-aligned in LPS. P is represented by a unit normal and a
    signed physical offset from the ROI center. The arbitrary in-plane center
    stored by Slicer is therefore never learned.
    """

    def __init__(
        self,
        lp_model: LPPlaneModel,
        df_model: DFMPRModel,
        mpr_spec: MPRSpec | None = None,
    ):
        super().__init__()
        self.lp_model = lp_model
        self.df_model = df_model
        self.mpr_spec = mpr_spec or MPRSpec()

    def _sampling_geometry(
        self,
        lp_out: dict[str, torch.Tensor],
        roi_half_extent_mm_xyz: torch.Tensor,
        teacher_normal: torch.Tensor | None,
        teacher_offset_mm: torch.Tensor | None,
        teacher_l_endpoints_norm: torch.Tensor | None,
        teacher_l_mask: torch.Tensor | None,
        teacher_forcing: float,
    ) -> dict[str, torch.Tensor]:
        pred_n = normalize_torch(lp_out["p_normal_lps"].float())
        pred_offset = lp_out["p_offset_mm"].float()
        pred_l = lp_out["l_endpoints_norm"].float()

        alpha = float(max(0.0, min(1.0, teacher_forcing)))
        if teacher_normal is not None and teacher_offset_mm is not None:
            gt_n = normalize_torch(teacher_normal.float())
            pred_n_aligned = _align_normal_sign(pred_n, gt_n)
            pred_offset_aligned = torch.where(
                (pred_n * gt_n).sum(-1) < 0, -pred_offset, pred_offset
            )
            sampled_n = normalize_torch((1.0 - alpha) * gt_n + alpha * pred_n_aligned)
            sampled_offset = (1.0 - alpha) * teacher_offset_mm.float() + alpha * pred_offset_aligned
        else:
            sampled_n = pred_n
            sampled_offset = pred_offset

        pred_long_mm = (pred_l[:, 1] - pred_l[:, 0]) * roi_half_extent_mm_xyz.float()
        sampled_long = pred_long_mm
        if teacher_l_endpoints_norm is not None and teacher_l_mask is not None:
            gt_long_mm = (
                teacher_l_endpoints_norm[:, 1].float()
                - teacher_l_endpoints_norm[:, 0].float()
            ) * roi_half_extent_mm_xyz.float()
            mask = teacher_l_mask.float().view(-1, 1) > 0.5
            blended = (1.0 - alpha) * gt_long_mm + alpha * pred_long_mm
            sampled_long = torch.where(mask, blended, pred_long_mm)

        # Plane point relative to the ROI center in physical mm is n * offset.
        center_mm = sampled_n * sampled_offset[:, None]
        center_norm = center_mm / roi_half_extent_mm_xyz.float().clamp_min(1e-6)
        u, v, sampled_n = inplane_basis_torch(sampled_n, sampled_long)
        return {
            "pred_normal": pred_n,
            "pred_offset_mm": pred_offset,
            "pred_l_endpoints_norm": pred_l,
            "sample_normal": sampled_n,
            "sample_offset_mm": sampled_offset,
            "sample_center_mm": center_mm,
            "sample_center_norm": center_norm,
            "sample_longitudinal_mm": sampled_long,
            "sample_u": u,
            "sample_v": v,
        }

    def forward(
        self,
        roi_image: torch.Tensor,
        roi_half_extent_mm_xyz: torch.Tensor,
        *,
        teacher_normal: torch.Tensor | None = None,
        teacher_offset_mm: torch.Tensor | None = None,
        teacher_l_endpoints_norm: torch.Tensor | None = None,
        teacher_l_mask: torch.Tensor | None = None,
        teacher_forcing: float = 1.0,
    ) -> dict[str, Any]:
        lp_out = self.lp_model(roi_image)
        geometry = self._sampling_geometry(
            lp_out,
            roi_half_extent_mm_xyz,
            teacher_normal,
            teacher_offset_mm,
            teacher_l_endpoints_norm,
            teacher_l_mask,
            teacher_forcing,
        )

        b = roi_image.shape[0]
        offsets = roi_image.new_tensor(self.mpr_spec.offsets_mm).view(1, -1).expand(b, -1)
        mpr = sample_three_plane_mpr(
            roi=roi_image,
            center_xyz_norm=geometry["sample_center_norm"].to(roi_image.dtype),
            normal_xyz=geometry["sample_normal"].to(roi_image.dtype),
            longitudinal_xyz=geometry["sample_longitudinal_mm"].to(roi_image.dtype),
            offsets_mm=offsets,
            output_hw=self.mpr_spec.output_hw,
            roi_half_extent_mm_xyz=roi_half_extent_mm_xyz.to(roi_image.dtype),
            mpr_half_width_mm=roi_image.new_tensor(self.mpr_spec.half_width_mm),
            mpr_half_height_mm=roi_image.new_tensor(self.mpr_spec.half_height_mm),
        )
        df_out = self.df_model(mpr)
        return {
            "lp": lp_out,
            "df": df_out,
            "mpr": mpr,
            "geometry": geometry,
        }


class SupportUNet3D(nn.Module):
    """
    Step 5 model for tooth/root/bone segmentation and root-surface support field.

    Heads:
      root_logits, bone_logits, support_presence_logits,
      support_distance_mm, support_thickness_mm.
    """

    def __init__(self, in_channels: int = 1, base: int = 16, max_distance_mm: float = 5.0):
        super().__init__()
        self.e1 = ConvBlock3D(in_channels, base)
        self.e2 = ConvBlock3D(base, base * 2, stride=2)
        self.e3 = ConvBlock3D(base * 2, base * 4, stride=2)
        self.e4 = ConvBlock3D(base * 4, base * 8, stride=2)
        self.b = ConvBlock3D(base * 8, base * 12, stride=2)
        self.u4 = Up3D(base * 12, base * 8, base * 8)
        self.u3 = Up3D(base * 8, base * 4, base * 4)
        self.u2 = Up3D(base * 4, base * 2, base * 2)
        self.u1 = Up3D(base * 2, base, base)
        self.seg_head = nn.Conv3d(base, 3, 1)
        self.field_head = nn.Conv3d(base, 2, 1)
        self.max_distance_mm = float(max_distance_mm)

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        s1 = self.e1(x)
        s2 = self.e2(s1)
        s3 = self.e3(s2)
        s4 = self.e4(s3)
        y = self.b(s4)
        y = self.u4(y, s4)
        y = self.u3(y, s3)
        y = self.u2(y, s2)
        y = self.u1(y, s1)
        seg = self.seg_head(y)
        field = torch.sigmoid(self.field_head(y)) * self.max_distance_mm
        return {
            "root_logits": seg[:, 0:1],
            "bone_logits": seg[:, 1:2],
            "support_presence_logits": seg[:, 2:3],
            "support_distance_mm": field[:, 0:1],
            "support_thickness_mm": field[:, 1:2],
        }
