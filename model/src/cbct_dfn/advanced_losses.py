from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F

from .advanced_models import inplane_basis_torch
from .geometry import normalize_torch, soft_argmax_2d, soft_argmax_3d
from .losses import df_loss, lp_loss, masked_mean


def gaussian_heatmaps_2d_torch(
    coords_xy: torch.Tensor,
    output_hw: tuple[int, int],
    sigma_px: float,
) -> torch.Tensor:
    """Create B,C,H,W Gaussian heatmaps from B,C,2 x/y coordinates."""
    b, c, _ = coords_xy.shape
    h, w = output_hw
    ys = torch.arange(h, device=coords_xy.device, dtype=torch.float32)
    xs = torch.arange(w, device=coords_xy.device, dtype=torch.float32)
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")
    dx = xx.view(1, 1, h, w) - coords_xy[..., 0].float().view(b, c, 1, 1)
    dy = yy.view(1, 1, h, w) - coords_xy[..., 1].float().view(b, c, 1, 1)
    return torch.exp(-(dx.square() + dy.square()) / (2.0 * float(sigma_px) ** 2))


def build_df_batch_from_xy(
    batch: dict[str, torch.Tensor],
    output_hw: tuple[int, int],
    sigma_px: float,
) -> dict[str, torch.Tensor]:
    d = batch["d_endpoints_xy"].float()
    f = batch["f_endpoints_xy"].float()
    coords = torch.cat([d, f], dim=1)
    out = dict(batch)
    out["endpoint_heatmaps"] = gaussian_heatmaps_2d_torch(coords, output_hw, sigma_px)
    return out


def teacher_forced_joint_loss(
    outputs: dict[str, Any],
    batch: dict[str, torch.Tensor],
    *,
    output_hw: tuple[int, int],
    sigma_px: float,
    lp_weight: float = 1.0,
    df_weight: float = 1.0,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    lp_total, lp_parts = lp_loss(outputs["lp"], batch)
    df_batch = build_df_batch_from_xy(batch, output_hw, sigma_px)
    df_total, df_parts = df_loss(outputs["df"], df_batch)
    total = lp_weight * lp_total + df_weight * df_total
    parts = {f"lp_{k}": v for k, v in lp_parts.items()}
    parts.update({f"df_{k}": v for k, v in df_parts.items()})
    parts["lp_total"] = lp_total.detach()
    parts["df_total"] = df_total.detach()
    return total, parts


def project_roi_points_to_mpr_xy(
    points_norm_xyz: torch.Tensor,
    roi_half_extent_mm_xyz: torch.Tensor,
    center_mm: torch.Tensor,
    normal_xyz: torch.Tensor,
    longitudinal_mm: torch.Tensor,
    output_hw: tuple[int, int],
    pixel_spacing_xy_mm: tuple[float, float],
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Project B,N,3 ROI-normalized points onto the current differentiable MPR.

    Returns B,N,2 coordinates and B,N absolute point-to-plane distances in mm.
    """
    u, v, n = inplane_basis_torch(normal_xyz.float(), longitudinal_mm.float())
    points_mm = points_norm_xyz.float() * roi_half_extent_mm_xyz.float()[:, None, :]
    diff = points_mm - center_mm.float()[:, None, :]
    sx, sy = pixel_spacing_xy_mm
    h, w = output_hw
    x = (diff * u[:, None, :]).sum(-1) / float(sx) + (w - 1) / 2.0
    y = (diff * v[:, None, :]).sum(-1) / float(sy) + (h - 1) / 2.0
    plane_distance = torch.abs((diff * n[:, None, :]).sum(-1))
    return torch.stack([x, y], dim=-1), plane_distance


def e2e_joint_loss(
    outputs: dict[str, Any],
    batch: dict[str, torch.Tensor],
    *,
    output_hw: tuple[int, int],
    pixel_spacing_xy_mm: tuple[float, float],
    sigma_px: float,
    lp_weight: float = 1.0,
    df_weight: float = 1.0,
    plane_endpoint_weight: float = 0.1,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    lp_total, lp_parts = lp_loss(outputs["lp"], batch)
    geom = outputs["geometry"]
    roi_half = batch["roi_half_extent_mm_xyz"]

    d_xy, d_plane = project_roi_points_to_mpr_xy(
        batch["d_endpoints_norm"], roi_half,
        geom["sample_center_mm"], geom["sample_normal"], geom["sample_longitudinal_mm"],
        output_hw, pixel_spacing_xy_mm,
    )
    f_xy, f_plane = project_roi_points_to_mpr_xy(
        batch["f_endpoints_norm"], roi_half,
        geom["sample_center_mm"], geom["sample_normal"], geom["sample_longitudinal_mm"],
        output_hw, pixel_spacing_xy_mm,
    )

    # Heatmap labels follow the current sampling frame but are detached. Gradient
    # reaches LP through grid_sample, not by moving the target coordinates.
    df_batch = dict(batch)
    df_batch["d_endpoints_xy"] = d_xy.detach()
    df_batch["f_endpoints_xy"] = f_xy.detach()
    df_batch["endpoint_heatmaps"] = gaussian_heatmaps_2d_torch(
        torch.cat([d_xy, f_xy], dim=1).detach(), output_hw, sigma_px
    )
    if "pixel_spacing_xy_mm" not in df_batch:
        spacing = batch["image"].new_tensor(pixel_spacing_xy_mm).view(1, 2)
        df_batch["pixel_spacing_xy_mm"] = spacing.expand(batch["image"].shape[0], -1)

    df_total, df_parts = df_loss(outputs["df"], df_batch)
    plane_penalty = masked_mean(d_plane.mean(-1), batch["d_endpoint_mask"])
    plane_penalty = plane_penalty + masked_mean(f_plane.mean(-1), batch["f_endpoint_mask"])

    total = lp_weight * lp_total + df_weight * df_total + plane_endpoint_weight * plane_penalty
    parts = {f"lp_{k}": v for k, v in lp_parts.items()}
    parts.update({f"df_{k}": v for k, v in df_parts.items()})
    parts.update({
        "lp_total": lp_total.detach(),
        "df_total": df_total.detach(),
        "endpoint_to_sampled_plane_mm": plane_penalty.detach(),
    })
    return total, parts


def centernet_focal_heatmap_loss(
    logits: torch.Tensor,
    target: torch.Tensor,
    channel_mask: torch.Tensor,
) -> torch.Tensor:
    """
    CenterNet-style focal loss for Gaussian target heatmaps.

    Target centers may be non-integer voxel coordinates. In that case the
    sampled Gaussian target may contain no voxel exactly equal to 1.0.
    Therefore, define exactly one positive peak voxel per valid channel using
    the target heatmap argmax, while retaining the Gaussian target as the
    negative weighting field.
    """
    pred = torch.sigmoid(logits.float()).clamp(1e-5, 1.0 - 1e-5)
    target = target.float()

    if pred.shape != target.shape:
        raise ValueError(
            f"Prediction/target shape mismatch: {tuple(pred.shape)} vs "
            f"{tuple(target.shape)}"
        )
    if channel_mask.shape != pred.shape[:2]:
        raise ValueError(
            f"channel_mask must have shape {tuple(pred.shape[:2])}, got "
            f"{tuple(channel_mask.shape)}"
        )

    flat_target = target.flatten(start_dim=2)
    peak_index = flat_target.argmax(dim=-1, keepdim=True)

    flat_pos = torch.zeros_like(flat_target)
    flat_pos.scatter_(dim=-1, index=peak_index, value=1.0)
    pos = flat_pos.view_as(target)
    neg = 1.0 - pos

    neg_weights = (1.0 - target).pow(4)

    pos_loss = -(
        torch.log(pred) * (1.0 - pred).pow(2) * pos
    ).sum(dim=(-3, -2, -1))

    neg_loss = -(
        torch.log(1.0 - pred) * pred.pow(2) * neg_weights * neg
    ).sum(dim=(-3, -2, -1))

    # Normalize the dense negative term so it does not scale with volume size.
    num_voxels = float(target.shape[-3] * target.shape[-2] * target.shape[-1])
    per_channel = pos_loss + neg_loss / num_voxels

    return masked_mean(per_channel, channel_mask)

def detector_v2_loss(
    outputs: torch.Tensor,
    batch: dict[str, torch.Tensor],
    heatmap_weight: float = 1.0,
    coord_weight: float = 0.5,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    logits = outputs
    target = batch["heatmap"]
    mask = batch["center_mask"]
    heatmap = centernet_focal_heatmap_loss(logits, target, mask)

    pred_xyz = soft_argmax_3d(logits.float())
    gt_xyz = batch["centers_xyz"].float()
    spacing = batch["spacing_xyz_mm"].float()[:, None, :]
    coord_mm = F.smooth_l1_loss(
        (pred_xyz - gt_xyz) * spacing,
        torch.zeros_like(gt_xyz),
        reduction="none",
        beta=1.0,
    ).sum(-1)
    coord = masked_mean(coord_mm, mask)
    total = heatmap_weight * heatmap + coord_weight * coord
    return total, {
        "heatmap_focal": heatmap.detach(),
        "coord_smooth_l1_mm": coord.detach(),
    }


def dice_loss(logits: torch.Tensor, target: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    prob = torch.sigmoid(logits)
    dims = tuple(range(2, logits.ndim))
    intersection = (prob * target).sum(dims)
    denom = prob.sum(dims) + target.sum(dims)
    return (1.0 - (2.0 * intersection + eps) / (denom + eps)).mean()


def support_field_loss(
    outputs: dict[str, torch.Tensor],
    batch: dict[str, torch.Tensor],
    segmentation_weight: float = 1.0,
    support_weight: float = 1.0,
    field_weight: float = 0.5,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    root = batch["root_mask"].float()
    bone = batch["bone_mask"].float()
    surface = batch["root_surface_mask"].float()
    support = batch["support_presence"].float()

    root_bce = F.binary_cross_entropy_with_logits(outputs["root_logits"], root)
    bone_bce = F.binary_cross_entropy_with_logits(outputs["bone_logits"], bone)
    root_dice = dice_loss(outputs["root_logits"], root)
    bone_dice = dice_loss(outputs["bone_logits"], bone)
    seg = 0.5 * (root_bce + bone_bce + root_dice + bone_dice)

    support_bce_raw = F.binary_cross_entropy_with_logits(
        outputs["support_presence_logits"], support, reduction="none"
    )
    support_bce = (support_bce_raw * surface).sum() / surface.sum().clamp_min(1.0)

    distance_l1 = (
        torch.abs(outputs["support_distance_mm"] - batch["support_distance_mm"].float()) * surface
    ).sum() / surface.sum().clamp_min(1.0)
    thickness_l1 = (
        torch.abs(outputs["support_thickness_mm"] - batch["support_thickness_mm"].float()) * surface
    ).sum() / surface.sum().clamp_min(1.0)
    field = 0.5 * (distance_l1 + thickness_l1)

    total = segmentation_weight * seg + support_weight * support_bce + field_weight * field
    return total, {
        "segmentation": seg.detach(),
        "support_bce": support_bce.detach(),
        "distance_l1_mm": distance_l1.detach(),
        "thickness_l1_mm": thickness_l1.detach(),
    }
