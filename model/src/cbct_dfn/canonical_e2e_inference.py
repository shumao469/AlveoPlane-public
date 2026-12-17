from __future__ import annotations

from typing import Any, Literal

import torch

from cbct_dfn.geometry import soft_argmax_2d
from cbct_dfn.poststep4 import (
    batched_endpoint_length_mm,
    teacher_longitudinal_fallback,
)


CanonicalMode = Literal["oracle", "reference", "deploy"]


def _endpoint_probability_map(logits: torch.Tensor) -> torch.Tensor:
    """Normalize every endpoint heatmap over HxW."""
    if logits.ndim != 4:
        raise ValueError("Expected endpoint logits with shape B,C,H,W")
    shape = logits.shape
    return torch.softmax(logits.float().flatten(2), dim=-1).reshape(shape)


def _plane_sign_symmetry_ensemble(
    model: torch.nn.Module,
    output: dict[str, Any],
) -> dict[str, torch.Tensor]:
    """Average the two mathematically equivalent signs of a predicted plane.

    A plane represented by normal/offset ``(n, d)`` is identical to
    ``(-n, -d)``. Under the project's MPR basis, changing between these two
    representations reverses the three adjacent-plane channels and mirrors the
    transverse image axis. We therefore obtain the second view exactly from
    the first MPR, without using any expert P/L tensor or D/F truth.
    """
    mpr = output.get("mpr")
    if mpr is None or mpr.ndim != 4:
        raise ValueError("Plane-sign TTA requires model output['mpr'] as B,C,H,W")
    if not hasattr(model, "df_model"):
        raise AttributeError("Plane-sign TTA requires model.df_model")
    mpr_spec = getattr(model, "mpr_spec", None)
    offsets = getattr(mpr_spec, "offsets_mm", None)
    if offsets is not None:
        values = tuple(float(value) for value in offsets)
        if len(values) < 1 or any(
            abs(values[index] + values[-1 - index]) > 1e-7
            for index in range(len(values))
        ):
            raise ValueError(
                "Plane-sign TTA requires sign-symmetric MPR offsets; "
                f"received {values}"
            )

    # (n,d) -> (-n,-d): adjacent offsets reverse and the u axis mirrors.
    opposite_mpr = torch.flip(mpr, dims=(1, 3))
    opposite_df = model.df_model(opposite_mpr)

    primary_logits = output["df"]["endpoint_logits"].float()
    opposite_logits = opposite_df["endpoint_logits"].float()
    primary_map = _endpoint_probability_map(primary_logits)
    # Return the opposite prediction to the primary transverse coordinate.
    opposite_map_aligned = torch.flip(
        _endpoint_probability_map(opposite_logits), dims=(-1,)
    )
    ensemble_map = 0.5 * (primary_map + opposite_map_aligned)
    ensemble_logits = torch.log(ensemble_map.clamp_min(1e-12))

    primary_coords = soft_argmax_2d(primary_logits)
    opposite_coords = soft_argmax_2d(opposite_logits)
    width = int(opposite_logits.shape[-1])
    opposite_coords_aligned = opposite_coords.clone()
    opposite_coords_aligned[..., 0] = (
        float(width - 1) - opposite_coords_aligned[..., 0]
    )
    ensemble_coords = soft_argmax_2d(ensemble_logits)

    primary_probability = torch.sigmoid(
        output["df"]["class_logits"].float()
    )
    opposite_probability = torch.sigmoid(
        opposite_df["class_logits"].float()
    )
    ensemble_probability = 0.5 * (
        primary_probability + opposite_probability
    )
    return {
        "coords_xy_px": ensemble_coords,
        "primary_coords_xy_px": primary_coords,
        "opposite_coords_xy_px_aligned": opposite_coords_aligned,
        "probabilities": ensemble_probability,
        "primary_probabilities": primary_probability,
        "opposite_probabilities": opposite_probability,
        "opposite_mpr": opposite_mpr,
        "opposite_endpoint_logits": opposite_logits,
        "primary_class_logits": output["df"]["class_logits"].float(),
        "opposite_class_logits": opposite_df["class_logits"].float(),
    }


def move_batch_to_device(
    batch: dict[str, Any],
    device: torch.device,
) -> dict[str, Any]:
    """Move tensors without changing strings or other metadata."""
    return {
        key: value.to(device, non_blocking=True)
        if torch.is_tensor(value)
        else value
        for key, value in batch.items()
    }


def _reference_teacher_kwargs(
    batch: dict[str, Any],
    *,
    teacher_forcing: float,
) -> dict[str, Any]:
    required = {
        "p_normal_lps",
        "p_offset_mm",
        "l_endpoints_norm",
        "l_mask",
        "d_endpoints_norm",
    }
    missing = required - set(batch)
    if missing:
        raise KeyError(
            "Reference/oracle inference requires detailed G01 tensors; "
            f"missing {sorted(missing)}"
        )
    teacher_long, teacher_long_mask = teacher_longitudinal_fallback(batch)
    return {
        "teacher_normal": batch["p_normal_lps"],
        "teacher_offset_mm": batch["p_offset_mm"],
        "teacher_l_endpoints_norm": teacher_long,
        "teacher_l_mask": teacher_long_mask,
        "teacher_forcing": float(teacher_forcing),
    }


def canonical_model_kwargs(
    batch: dict[str, Any],
    mode: CanonicalMode,
) -> dict[str, Any]:
    """
    Return the only supported geometry inputs.

    ``reference`` exactly reproduces script 64's historical automatic-P path:
    teacher_forcing=1, while expert P is supplied only to resolve the sign of a
    plane normal. ``deploy`` is the genuinely label-free deployment path used
    for G02/G03. The G01 gate measures whether that sign dependency matters.
    """
    if mode == "oracle":
        return _reference_teacher_kwargs(batch, teacher_forcing=0.0)
    if mode == "reference":
        return _reference_teacher_kwargs(batch, teacher_forcing=1.0)
    if mode == "deploy":
        return {
            "teacher_normal": None,
            "teacher_offset_mm": None,
            "teacher_l_endpoints_norm": None,
            "teacher_l_mask": None,
            "teacher_forcing": 1.0,
        }
    raise ValueError(f"Unsupported canonical mode: {mode!r}")


@torch.no_grad()
def canonical_e2e_forward(
    model: torch.nn.Module,
    batch: dict[str, Any],
    *,
    mode: CanonicalMode,
    deploy_plane_symmetry_tta: bool = False,
) -> dict[str, Any]:
    """Run the shared 64/102 forward path and derive physical endpoints."""
    required = {"image", "roi_half_extent_mm_xyz", "pixel_spacing_xy_mm"}
    missing = required - set(batch)
    if missing:
        raise KeyError(f"Canonical inference batch is missing {sorted(missing)}")

    output = model(
        batch["image"],
        batch["roi_half_extent_mm_xyz"],
        **canonical_model_kwargs(batch, mode),
    )
    if deploy_plane_symmetry_tta and mode != "deploy":
        raise ValueError("Plane-sign symmetry TTA is valid only in deploy mode")

    symmetry = None
    if deploy_plane_symmetry_tta:
        symmetry = _plane_sign_symmetry_ensemble(model, output)
        coords = symmetry["coords_xy_px"]
        probabilities = symmetry["probabilities"]
    else:
        coords = soft_argmax_2d(output["df"]["endpoint_logits"].float())
        probabilities = torch.sigmoid(
            output["df"]["class_logits"].float()
        )
    spacing = batch["pixel_spacing_xy_mm"].float()
    d_length = batched_endpoint_length_mm(coords[:, 0:2], spacing)
    f_length = batched_endpoint_length_mm(coords[:, 2:4], spacing)
    result = {
        "output": output,
        "coords_xy_px": coords,
        "D_pred_length_mm": d_length,
        "F_pred_length_mm": f_length,
        "D_aux_probability": probabilities[:, 0],
        "F_probability": probabilities[:, 1],
        "plane_symmetry_tta": bool(deploy_plane_symmetry_tta),
    }
    if symmetry is not None:
        primary_d_length = batched_endpoint_length_mm(
            symmetry["primary_coords_xy_px"][:, 0:2], spacing
        )
        opposite_d_length = batched_endpoint_length_mm(
            symmetry["opposite_coords_xy_px_aligned"][:, 0:2], spacing
        )
        primary_f_length = batched_endpoint_length_mm(
            symmetry["primary_coords_xy_px"][:, 2:4], spacing
        )
        opposite_f_length = batched_endpoint_length_mm(
            symmetry["opposite_coords_xy_px_aligned"][:, 2:4], spacing
        )
        result.update(
            {
                "plane_sign_primary_probabilities": symmetry["primary_probabilities"],
                "plane_sign_opposite_probabilities": symmetry["opposite_probabilities"],
                "plane_sign_primary_class_logits": symmetry["primary_class_logits"],
                "plane_sign_opposite_class_logits": symmetry["opposite_class_logits"],
                "D_plane_sign_abs_disagreement_mm": torch.abs(
                    primary_d_length - opposite_d_length
                ),
                "F_plane_sign_abs_disagreement_mm": torch.abs(
                    primary_f_length - opposite_f_length
                ),
                "D_aux_plane_sign_abs_disagreement": torch.abs(
                    symmetry["primary_probabilities"][:, 0]
                    - symmetry["opposite_probabilities"][:, 0]
                ),
                "F_plane_sign_abs_disagreement": torch.abs(
                    symmetry["primary_probabilities"][:, 1]
                    - symmetry["opposite_probabilities"][:, 1]
                ),
            }
        )
    return result


def plane_errors(
    result: dict[str, Any],
    batch: dict[str, Any],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return sign-invariant P-normal angle and offset errors for detailed G01."""
    output = result["output"]
    pred_normal = torch.nn.functional.normalize(
        output["lp"]["p_normal_lps"].float(), dim=-1
    )
    true_normal = torch.nn.functional.normalize(
        batch["p_normal_lps"].float(), dim=-1
    )
    signed_cosine = (pred_normal * true_normal).sum(-1)
    cosine = torch.abs(signed_cosine).clamp(-1, 1)
    angle = torch.rad2deg(torch.acos(cosine))
    offset = torch.abs(
        torch.where(signed_cosine < 0, -1.0, 1.0)
        * output["lp"]["p_offset_mm"].float()
        - batch["p_offset_mm"].float()
    )
    return angle, offset
