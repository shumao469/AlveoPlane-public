from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F


# CBCT label-free AMP hotfix v1.3.1
def _binary_cross_entropy_probability_fp32(
    input: torch.Tensor,
    target: torch.Tensor,
    weight: torch.Tensor | None = None,
    size_average: bool | None = None,
    reduce: bool | None = None,
    reduction: str = "mean",
) -> torch.Tensor:
    """Probability-space BCE in a numerically safe FP32 AMP subregion.

    The surrounding model forward may remain under autocast.  Casting with
    ``Tensor.float()`` preserves autograd links to the student outputs.
    Targets are detached because teacher probabilities are supervision rather
    than trainable quantities.
    """
    if input.shape != target.shape:
        raise ValueError(
            "BCE input/target shape mismatch: "
            f"input={tuple(input.shape)}, target={tuple(target.shape)}"
        )
    if not input.is_floating_point() or not target.is_floating_point():
        raise TypeError(
            "Probability BCE requires floating tensors: "
            f"input={input.dtype}, target={target.dtype}"
        )

    weight_fp32 = None if weight is None else weight.float()
    with torch.autocast(device_type=input.device.type, enabled=False):
        return F.binary_cross_entropy(
            input.float(),
            target.detach().float(),
            weight=weight_fp32,
            size_average=size_average,
            reduce=reduce,
            reduction=reduction,
        )

from cbct_dfn.advanced_losses import project_roi_points_to_mpr_xy
from cbct_dfn.geometry import endpoint_length_mm, normalize_torch, soft_argmax_2d
from cbct_dfn.losses import masked_mean
from cbct_dfn.poststep4 import teacher_longitudinal_fallback


CONTRACT_VERSION = "1.3.0"


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def json_sha256(value: Any) -> str:
    encoded = json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def probability_map(logits: torch.Tensor, temperature: float = 1.0) -> torch.Tensor:
    if logits.ndim != 4:
        raise ValueError(f"Expected B,C,H,W endpoint logits, got {tuple(logits.shape)}")
    shape = logits.shape
    return torch.softmax(
        logits.float().flatten(2) / float(temperature), dim=-1
    ).reshape(shape)


def probability_to_logit(probability: torch.Tensor) -> torch.Tensor:
    p = probability.float().clamp(1e-5, 1.0 - 1e-5)
    return torch.log(p) - torch.log1p(-p)


def endpoint_lengths(
    coordinates_xy: torch.Tensor,
    spacing_xy_mm: torch.Tensor,
) -> torch.Tensor:
    return torch.stack(
        [
            endpoint_length_mm(coordinates_xy[:, 0:2], spacing_xy_mm.float()),
            endpoint_length_mm(coordinates_xy[:, 2:4], spacing_xy_mm.float()),
        ],
        dim=1,
    )


@dataclass
class SymmetricStudentOutput:
    model_output: dict[str, Any]
    opposite_df: dict[str, torch.Tensor]
    endpoint_probability: torch.Tensor
    endpoint_coordinates_xy: torch.Tensor
    class_probability: torch.Tensor
    lengths_mm: torch.Tensor
    primary_endpoint_probability: torch.Tensor
    opposite_endpoint_probability_aligned: torch.Tensor
    primary_class_probability: torch.Tensor
    opposite_class_probability: torch.Tensor


def label_free_symmetric_forward(
    model: torch.nn.Module,
    image: torch.Tensor,
    roi_half_extent_mm_xyz: torch.Tensor,
    pixel_spacing_xy_mm: torch.Tensor,
) -> SymmetricStudentOutput:
    """The deploy graph: image/ROI tensors only, with plane-sign symmetry TTA."""
    output = model(
        image,
        roi_half_extent_mm_xyz,
        teacher_normal=None,
        teacher_offset_mm=None,
        teacher_l_endpoints_norm=None,
        teacher_l_mask=None,
        teacher_forcing=1.0,
    )
    offsets = tuple(float(value) for value in model.mpr_spec.offsets_mm)
    if not offsets or any(
        abs(offsets[index] + offsets[-1 - index]) > 1e-7
        for index in range(len(offsets))
    ):
        raise ValueError(
            "Label-free symmetry training requires sign-symmetric MPR offsets; "
            f"received {offsets}"
        )

    opposite_mpr = torch.flip(output["mpr"], dims=(1, 3))
    opposite_df = model.df_model(opposite_mpr)
    primary_map = probability_map(output["df"]["endpoint_logits"])
    opposite_map = torch.flip(
        probability_map(opposite_df["endpoint_logits"]), dims=(-1,)
    )
    endpoint_map = 0.5 * (primary_map + opposite_map)
    coordinates = soft_argmax_2d(torch.log(endpoint_map.clamp_min(1e-12)))

    primary_class = torch.sigmoid(output["df"]["class_logits"].float())
    opposite_class = torch.sigmoid(opposite_df["class_logits"].float())
    class_probability = 0.5 * (primary_class + opposite_class)
    lengths = endpoint_lengths(coordinates, pixel_spacing_xy_mm)
    return SymmetricStudentOutput(
        model_output=output,
        opposite_df=opposite_df,
        endpoint_probability=endpoint_map,
        endpoint_coordinates_xy=coordinates,
        class_probability=class_probability,
        lengths_mm=lengths,
        primary_endpoint_probability=primary_map,
        opposite_endpoint_probability_aligned=opposite_map,
        primary_class_probability=primary_class,
        opposite_class_probability=opposite_class,
    )


@torch.no_grad()
def label_assisted_teacher_forward(
    teacher: torch.nn.Module,
    batch: dict[str, torch.Tensor],
) -> dict[str, torch.Tensor]:
    """Historical formal-64 automatic-P teacher, used on outer-train rows only."""
    teacher_longitudinal, teacher_longitudinal_mask = teacher_longitudinal_fallback(batch)
    output = teacher(
        batch["image"],
        batch["roi_half_extent_mm_xyz"],
        teacher_normal=batch["p_normal_lps"],
        teacher_offset_mm=batch["p_offset_mm"],
        teacher_l_endpoints_norm=teacher_longitudinal,
        teacher_l_mask=teacher_longitudinal_mask,
        teacher_forcing=1.0,
    )
    endpoint_map = probability_map(output["df"]["endpoint_logits"])
    coordinates = soft_argmax_2d(output["df"]["endpoint_logits"].float())
    return {
        "endpoint_probability": endpoint_map,
        "endpoint_coordinates_xy": coordinates,
        "class_probability": torch.sigmoid(output["df"]["class_logits"].float()),
        "lengths_mm": endpoint_lengths(coordinates, batch["pixel_spacing_xy_mm"]),
    }


def _masked_smooth_l1(
    prediction: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
    beta: float,
) -> torch.Tensor:
    values = F.smooth_l1_loss(
        prediction.float(), target.float(), reduction="none", beta=float(beta)
    )
    while values.ndim > mask.ndim:
        values = values.mean(dim=-1)
    return masked_mean(values, mask.float())


def _soft_cross_entropy(
    probability: torch.Tensor,
    target_probability: torch.Tensor,
) -> torch.Tensor:
    p = probability.float().clamp_min(1e-12)
    q = target_probability.float().clamp_min(1e-12)
    return -(q * torch.log(p)).flatten(2).sum(-1).mean()


def _weighted_binary_cross_entropy(
    logits: torch.Tensor,
    targets: torch.Tensor,
    pos_weight: torch.Tensor,
) -> torch.Tensor:
    return F.binary_cross_entropy_with_logits(
        logits.float(),
        targets.float(),
        pos_weight=pos_weight.to(logits.device).float(),
    )


def label_free_distillation_loss(
    student: torch.nn.Module,
    teacher: torch.nn.Module,
    batch: dict[str, torch.Tensor],
    *,
    pos_weight: torch.Tensor,
    config: dict[str, Any],
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Train the exact no-P deployment graph on one outer-training batch.

    The frozen teacher is allowed to use P only because every row in this
    function belongs to the four outer-training folds. The student call is
    structurally restricted to image, ROI extent, and pixel spacing.
    """
    student_out = label_free_symmetric_forward(
        student,
        batch["image"],
        batch["roi_half_extent_mm_xyz"],
        batch["pixel_spacing_xy_mm"],
    )
    teacher_out = label_assisted_teacher_forward(teacher, batch)

    weights = config.get("loss", {})
    teacher_endpoint = _soft_cross_entropy(
        student_out.endpoint_probability,
        teacher_out["endpoint_probability"],
    )
    teacher_class = _binary_cross_entropy_probability_fp32(
        student_out.class_probability.float().clamp(1e-5, 1.0 - 1e-5),
        teacher_out["class_probability"].float(),
    )
    teacher_length = F.smooth_l1_loss(
        student_out.lengths_mm,
        teacher_out["lengths_mm"],
        beta=float(weights.get("length_beta_mm", 0.5)),
    )

    hard_target = torch.stack(
        [batch["d_positive"], batch["f_positive"]], dim=1
    ).float()
    class_logits = probability_to_logit(student_out.class_probability)
    hard_aux_class = _weighted_binary_cross_entropy(
        class_logits, hard_target, pos_weight
    )
    hard_f_class = _weighted_binary_cross_entropy(
        class_logits[:, 1], hard_target[:, 1], pos_weight[1]
    )
    d_boundary_scale = float(weights.get("d_boundary_scale_mm", 0.35))
    d_boundary_logits = (
        student_out.lengths_mm[:, 0]
        - float(weights.get("d_positive_threshold_mm", 2.0))
    ) / d_boundary_scale
    hard_d_boundary = _weighted_binary_cross_entropy(
        d_boundary_logits, hard_target[:, 0], pos_weight[0]
    )

    length_target = torch.stack(
        [batch["d_length_mm"], batch["f_length_mm"]], dim=1
    ).float()
    length_mask = torch.stack(
        [batch["d_endpoint_mask"], batch["f_endpoint_mask"]], dim=1
    ).float()
    hard_length = _masked_smooth_l1(
        student_out.lengths_mm,
        length_target,
        length_mask,
        beta=float(weights.get("length_beta_mm", 0.5)),
    )

    geometry = student_out.model_output["geometry"]
    output_hw = tuple(int(value) for value in student.mpr_spec.output_hw)
    pixel_spacing = tuple(
        float(value) for value in student.mpr_spec.pixel_spacing_xy_mm
    )
    d_xy, d_plane = project_roi_points_to_mpr_xy(
        batch["d_endpoints_norm"],
        batch["roi_half_extent_mm_xyz"],
        geometry["sample_center_mm"],
        geometry["sample_normal"],
        geometry["sample_longitudinal_mm"],
        output_hw,
        pixel_spacing,
    )
    f_xy, f_plane = project_roi_points_to_mpr_xy(
        batch["f_endpoints_norm"],
        batch["roi_half_extent_mm_xyz"],
        geometry["sample_center_mm"],
        geometry["sample_normal"],
        geometry["sample_longitudinal_mm"],
        output_hw,
        pixel_spacing,
    )
    hard_coordinates = _masked_smooth_l1(
        student_out.endpoint_coordinates_xy[:, 0:2],
        d_xy.detach(),
        batch["d_endpoint_mask"],
        beta=2.0,
    ) + _masked_smooth_l1(
        student_out.endpoint_coordinates_xy[:, 2:4],
        f_xy.detach(),
        batch["f_endpoint_mask"],
        beta=2.0,
    )
    endpoint_to_plane = masked_mean(
        d_plane.mean(-1), batch["d_endpoint_mask"]
    ) + masked_mean(f_plane.mean(-1), batch["f_endpoint_mask"])

    predicted_normal = normalize_torch(
        student_out.model_output["lp"]["p_normal_lps"].float()
    )
    true_normal = normalize_torch(batch["p_normal_lps"].float())
    normal_cosine = torch.abs(
        (predicted_normal * true_normal).sum(-1)
    ).clamp(0.0, 1.0)
    plane_normal = masked_mean(1.0 - normal_cosine, batch["p_mask"])
    predicted_center = (
        predicted_normal
        * student_out.model_output["lp"]["p_offset_mm"].float()[:, None]
    )
    true_center = true_normal * batch["p_offset_mm"].float()[:, None]
    plane_center = _masked_smooth_l1(
        predicted_center,
        true_center,
        batch["p_mask"],
        beta=float(weights.get("plane_center_beta_mm", 0.5)),
    )

    predicted_l = student_out.model_output["lp"]["l_endpoints_norm"].float()
    longitudinal = _masked_smooth_l1(
        predicted_l,
        batch["l_endpoints_norm"],
        batch["l_mask"],
        beta=0.05,
    )

    symmetry_endpoint = 0.5 * (
        _soft_cross_entropy(
            student_out.primary_endpoint_probability,
            student_out.opposite_endpoint_probability_aligned.detach(),
        )
        + _soft_cross_entropy(
            student_out.opposite_endpoint_probability_aligned,
            student_out.primary_endpoint_probability.detach(),
        )
    )
    symmetry_class = F.mse_loss(
        student_out.primary_class_probability,
        student_out.opposite_class_probability,
    )

    parts = {
        "teacher_endpoint_ce": teacher_endpoint,
        "teacher_class_bce": teacher_class,
        "teacher_length_mm": teacher_length,
        "hard_aux_class_bce": hard_aux_class,
        "hard_f_class_bce": hard_f_class,
        "hard_d_boundary_bce": hard_d_boundary,
        "hard_length_mm": hard_length,
        "hard_coordinate_px": hard_coordinates,
        "endpoint_to_plane_mm": endpoint_to_plane,
        "plane_normal": plane_normal,
        "plane_center_mm": plane_center,
        "longitudinal": longitudinal,
        "symmetry_endpoint_ce": symmetry_endpoint,
        "symmetry_class_mse": symmetry_class,
    }
    default_weights = {
        "teacher_endpoint_ce": 1.0,
        "teacher_class_bce": 0.5,
        "teacher_length_mm": 0.5,
        "hard_aux_class_bce": 0.25,
        "hard_f_class_bce": 1.0,
        "hard_d_boundary_bce": 1.0,
        "hard_length_mm": 1.0,
        "hard_coordinate_px": 0.05,
        "endpoint_to_plane_mm": 0.1,
        "plane_normal": 0.25,
        "plane_center_mm": 0.25,
        "longitudinal": 0.1,
        "symmetry_endpoint_ce": 0.25,
        "symmetry_class_mse": 0.25,
    }
    total = sum(
        float(weights.get(name + "_weight", default_weight)) * parts[name]
        for name, default_weight in default_weights.items()
    )
    return total, {name: value.detach() for name, value in parts.items()}


class ExponentialMovingAverage:
    def __init__(self, model: torch.nn.Module, decay: float = 0.995):
        self.decay = float(decay)
        self.shadow = {
            key: value.detach().clone()
            for key, value in model.state_dict().items()
        }

    @torch.no_grad()
    def update(self, model: torch.nn.Module) -> None:
        current = model.state_dict()
        for key, value in current.items():
            if not torch.is_floating_point(value):
                self.shadow[key].copy_(value)
            else:
                self.shadow[key].mul_(self.decay).add_(
                    value.detach(), alpha=1.0 - self.decay
                )

    def state_dict(self) -> dict[str, torch.Tensor]:
        return self.shadow

    def load_state_dict(self, state: dict[str, torch.Tensor]) -> None:
        if set(state) != set(self.shadow):
            raise ValueError("EMA state keys do not match the model")
        self.shadow = {key: value.detach().clone() for key, value in state.items()}
