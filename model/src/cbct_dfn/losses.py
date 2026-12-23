from __future__ import annotations

import torch
import torch.nn.functional as F

from .geometry import endpoint_length_mm, plane_normal_loss, soft_argmax_2d, soft_argmax_3d


def masked_mean(values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    mask = mask.to(values.dtype)
    while mask.ndim < values.ndim:
        mask = mask.unsqueeze(-1)
    denom = mask.sum().clamp_min(1.0)
    return (values * mask).sum() / denom


def detector_loss(
    pred_logits: torch.Tensor | dict[str, torch.Tensor],
    target_heatmaps_or_batch: torch.Tensor | dict[str, torch.Tensor],
    center_mask: torch.Tensor | None = None,
    coord_weight: float = 0.25,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Loss for the 12-channel whole-CBCT tooth detector.

    The generic training engine calls every loss as ``loss_fn(outputs, batch)``.
    Earlier detector code instead expected three positional tensors, which caused
    ``TypeError: detector_loss() missing ... center_mask`` during training.

    This implementation supports both interfaces:

    1. ``detector_loss(logits, batch)`` (preferred; used by the engine), where
       ``batch`` contains ``heatmap`` and ``center_mask``.
    2. ``detector_loss(logits, heatmaps, center_mask)`` (legacy/smoke tests).
    """
    if isinstance(pred_logits, dict):
        # Future-proofing if a detector later returns a structured output.
        if "heatmap_logits" in pred_logits:
            pred_logits = pred_logits["heatmap_logits"]
        elif "logits" in pred_logits:
            pred_logits = pred_logits["logits"]
        else:
            raise KeyError(
                "Detector output dict must contain 'heatmap_logits' or 'logits'."
            )

    if isinstance(target_heatmaps_or_batch, dict):
        batch = target_heatmaps_or_batch
        if "heatmap" not in batch:
            raise KeyError("Detector batch is missing required key 'heatmap'.")
        if "center_mask" not in batch:
            raise KeyError("Detector batch is missing required key 'center_mask'.")
        target_heatmaps = batch["heatmap"]
        center_mask = batch["center_mask"]
    else:
        target_heatmaps = target_heatmaps_or_batch
        if center_mask is None:
            raise TypeError(
                "center_mask is required when detector_loss is called with "
                "target heatmaps instead of a batch dictionary."
            )

    if pred_logits.shape != target_heatmaps.shape:
        raise ValueError(
            "Detector prediction/target shape mismatch: "
            f"{tuple(pred_logits.shape)} vs {tuple(target_heatmaps.shape)}"
        )
    if center_mask.shape != pred_logits.shape[:2]:
        raise ValueError(
            "center_mask must have shape [B,C] matching detector channels; "
            f"got {tuple(center_mask.shape)} for logits {tuple(pred_logits.shape)}"
        )

    # Run numerically sensitive probability/coordinate operations in float32,
    # even when the surrounding forward pass uses CUDA autocast/FP16.
    logits_f = pred_logits.float()
    target_f = target_heatmaps.float()
    mask_f = center_mask.float()

    pred = torch.sigmoid(logits_f)
    per_channel = ((pred - target_f) ** 2).mean(dim=(-3, -2, -1))
    heatmap = masked_mean(per_channel, mask_f)

    pred_xyz = soft_argmax_3d(logits_f)
    target_xyz = soft_argmax_3d((target_f.clamp_min(1e-6)).log())
    coord_error = torch.linalg.vector_norm(pred_xyz - target_xyz, dim=-1)
    coord = masked_mean(coord_error, mask_f)
    total = heatmap + coord_weight * coord
    return total, {"heatmap": heatmap.detach(), "coord_vox": coord.detach()}


def lp_loss(
    outputs: dict[str, torch.Tensor],
    batch: dict[str, torch.Tensor],
    endpoint_weight: float = 1.0,
    direction_weight: float = 0.25,
    normal_weight: float = 1.0,
    offset_weight: float = 0.1,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    pred_l = outputs["l_endpoints_norm"]
    gt_l = batch["l_endpoints_norm"]
    l_mask = batch["l_mask"]
    endpoint = masked_mean(torch.abs(pred_l - gt_l).mean(dim=(-2, -1)), l_mask)

    pred_dir = pred_l[:, 1] - pred_l[:, 0]
    gt_dir = gt_l[:, 1] - gt_l[:, 0]
    pred_dir = F.normalize(pred_dir, dim=-1)
    gt_dir = F.normalize(gt_dir, dim=-1)
    direction = masked_mean(1.0 - (pred_dir * gt_dir).sum(-1), l_mask)

    p_mask = batch["p_mask"]
    normal = masked_mean(
        plane_normal_loss(outputs["p_normal_lps"], batch["p_normal_lps"]),
        p_mask,
    )
    offset = masked_mean(
        torch.abs(
            torch.where(
                (F.normalize(outputs["p_normal_lps"], dim=-1)
                 * F.normalize(batch["p_normal_lps"], dim=-1)).sum(-1) < 0,
                -1.0,
                1.0,
            ) * outputs["p_offset_mm"] - batch["p_offset_mm"]
        ),
        p_mask,
    )

    total = (
        endpoint_weight * endpoint
        + direction_weight * direction
        + normal_weight * normal
        + offset_weight * offset
    )
    return total, {
        "l_endpoint_norm_l1": endpoint.detach(),
        "l_direction": direction.detach(),
        "p_normal": normal.detach(),
        "p_offset_mm_l1": offset.detach(),
    }


def df_loss(
    outputs: dict[str, torch.Tensor],
    batch: dict[str, torch.Tensor],
    heatmap_weight: float = 1.0,
    class_weight: float = 1.0,
    length_weight: float = 0.25,
    coord_weight: float = 0.1,
    consistency_weight: float = 0.1,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    pred_heat = torch.sigmoid(outputs["endpoint_logits"])
    gt_heat = batch["endpoint_heatmaps"]
    d_mask = batch["d_endpoint_mask"]
    f_mask = batch["f_endpoint_mask"]
    channel_mask = torch.stack([d_mask, d_mask, f_mask, f_mask], dim=1)
    per_channel = ((pred_heat - gt_heat) ** 2).mean(dim=(-2, -1))
    heatmap = masked_mean(per_channel, channel_mask)

    class_target = torch.stack([batch["d_positive"], batch["f_positive"]], dim=1)
    class_loss = F.binary_cross_entropy_with_logits(outputs["class_logits"], class_target)

    length_target = torch.stack([batch["d_length_mm"], batch["f_length_mm"]], dim=1)
    length_mask = torch.stack([d_mask, f_mask], dim=1)
    aux_length = masked_mean(torch.abs(outputs["length_mm_aux"] - length_target), length_mask)

    coords = soft_argmax_2d(outputs["endpoint_logits"])
    d_pred = coords[:, 0:2]
    f_pred = coords[:, 2:4]
    d_coord = torch.abs(d_pred - batch["d_endpoints_xy"]).mean(dim=(-2, -1))
    f_coord = torch.abs(f_pred - batch["f_endpoints_xy"]).mean(dim=(-2, -1))
    coord = masked_mean(torch.stack([d_coord, f_coord], dim=1), length_mask)

    spacing = batch["pixel_spacing_xy_mm"]
    d_geom = endpoint_length_mm(d_pred, spacing)
    f_geom = endpoint_length_mm(f_pred, spacing)
    geom_lengths = torch.stack([d_geom, f_geom], dim=1)
    consistency = masked_mean(
        torch.abs(outputs["length_mm_aux"] - geom_lengths),
        length_mask,
    )

    total = (
        heatmap_weight * heatmap
        + class_weight * class_loss
        + length_weight * aux_length
        + coord_weight * coord
        + consistency_weight * consistency
    )
    return total, {
        "heatmap": heatmap.detach(),
        "class_bce": class_loss.detach(),
        "length_l1_mm": aux_length.detach(),
        "coord_l1_px": coord.detach(),
        "length_consistency_mm": consistency.detach(),
    }
