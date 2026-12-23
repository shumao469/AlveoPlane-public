from __future__ import annotations

import numpy as np
import torch

from .geometry import endpoint_length_mm, soft_argmax_2d, soft_argmax_3d


@torch.no_grad()
def detector_metrics(logits: torch.Tensor, batch: dict[str, torch.Tensor]) -> dict[str, float]:
    pred = soft_argmax_3d(logits)
    target = batch["centers_xyz"]
    mask = batch["center_mask"] > 0
    errors = torch.linalg.vector_norm(pred - target, dim=-1)
    values = errors[mask]
    return {
        "center_error_vox_mean": float(values.mean().item()) if values.numel() else float("nan"),
        "center_error_vox_median": float(values.median().item()) if values.numel() else float("nan"),
    }


@torch.no_grad()
def lp_metrics(outputs: dict[str, torch.Tensor], batch: dict[str, torch.Tensor]) -> dict[str, float]:
    result: dict[str, float] = {}
    l_mask = batch["l_mask"] > 0
    if l_mask.any():
        endpoint = torch.linalg.vector_norm(
            outputs["l_endpoints_norm"] - batch["l_endpoints_norm"], dim=-1
        ).mean(dim=-1)
        result["l_endpoint_norm_error"] = float(endpoint[l_mask].mean().item())
        pred_dir = torch.nn.functional.normalize(
            outputs["l_endpoints_norm"][:, 1] - outputs["l_endpoints_norm"][:, 0], dim=-1
        )
        gt_dir = torch.nn.functional.normalize(
            batch["l_endpoints_norm"][:, 1] - batch["l_endpoints_norm"][:, 0], dim=-1
        )
        angle = torch.rad2deg(torch.acos(((pred_dir * gt_dir).sum(-1)).clamp(-1, 1)))
        result["l_direction_deg"] = float(angle[l_mask].mean().item())
    p_mask = batch["p_mask"] > 0
    if p_mask.any():
        pred_n = torch.nn.functional.normalize(outputs["p_normal_lps"], dim=-1)
        gt_n = torch.nn.functional.normalize(batch["p_normal_lps"], dim=-1)
        cos = torch.abs((pred_n * gt_n).sum(-1)).clamp(-1, 1)
        angle = torch.rad2deg(torch.acos(cos))
        result["p_normal_deg"] = float(angle[p_mask].mean().item())
        offset = torch.abs(outputs["p_offset_mm"] - batch["p_offset_mm"])
        result["p_offset_mm"] = float(offset[p_mask].mean().item())
    return result


@torch.no_grad()
def df_metrics(outputs: dict[str, torch.Tensor], batch: dict[str, torch.Tensor], d_threshold_mm: float = 2.0) -> dict[str, float]:
    coords = soft_argmax_2d(outputs["endpoint_logits"])
    spacing = batch["pixel_spacing_xy_mm"]
    d_len = endpoint_length_mm(coords[:, 0:2], spacing)
    f_len = endpoint_length_mm(coords[:, 2:4], spacing)
    f_prob = torch.sigmoid(outputs["class_logits"][:, 1])
    d_pred = d_len > d_threshold_mm
    f_pred = f_prob >= 0.5
    d_true = batch["d_positive"] > 0.5
    f_true = batch["f_positive"] > 0.5

    def binary_stats(pred, true, prefix):
        tp = ((pred == 1) & (true == 1)).sum().item()
        tn = ((pred == 0) & (true == 0)).sum().item()
        fp = ((pred == 1) & (true == 0)).sum().item()
        fn = ((pred == 0) & (true == 1)).sum().item()
        return {
            f"{prefix}_accuracy": (tp + tn) / max(tp + tn + fp + fn, 1),
            f"{prefix}_sensitivity": tp / max(tp + fn, 1),
            f"{prefix}_specificity": tn / max(tn + fp, 1),
        }

    result = {}
    result.update(binary_stats(d_pred, d_true, "D"))
    result.update(binary_stats(f_pred, f_true, "F"))
    d_mask = batch["d_endpoint_mask"] > 0
    f_mask = batch["f_endpoint_mask"] > 0
    if d_mask.any():
        result["D_length_mae_mm"] = float(
            torch.abs(d_len[d_mask] - batch["d_length_mm"][d_mask]).mean().item()
        )
    if f_mask.any():
        result["F_length_mae_mm"] = float(
            torch.abs(f_len[f_mask] - batch["f_length_mm"][f_mask]).mean().item()
        )
    return result
