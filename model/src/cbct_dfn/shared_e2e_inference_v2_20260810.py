from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import torch

from cbct_dfn.canonical_e2e_inference import canonical_e2e_forward, plane_errors
from cbct_dfn.poststep4_models import build_e2e_model
from cbct_dfn.utils import set_seed


ForwardMode = Literal["oracle", "reference", "deploy"]
DEPLOY_INPUT_KEYS = (
    "image",
    "roi_half_extent_mm_xyz",
    "pixel_spacing_xy_mm",
)


def configure_runtime(
    *,
    seed: int = 20260719,
    deterministic: bool = True,
    disable_tf32: bool = True,
) -> None:
    """Apply one numerical runtime contract to formal and locked inference."""
    set_seed(int(seed), deterministic=bool(deterministic))
    if disable_tf32 and torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False


def build_model(
    config: dict[str, Any],
    checkpoint: str | Path,
    device: torch.device,
) -> torch.nn.Module:
    """The only supported checkpoint/model construction path for 64 and batch inference."""
    return build_e2e_model(config, checkpoint, device)


def _deploy_only_batch(batch: dict[str, Any]) -> dict[str, Any]:
    missing = set(DEPLOY_INPUT_KEYS) - set(batch)
    if missing:
        raise KeyError(f"Deploy batch is missing {sorted(missing)}")
    return {key: batch[key] for key in DEPLOY_INPUT_KEYS}


def forward_batch(
    model: torch.nn.Module,
    batch: dict[str, Any],
    *,
    mode: ForwardMode,
    deploy_plane_symmetry_tta: bool = False,
) -> dict[str, Any]:
    """The only supported model forward for formal evaluation and locked inference.

    Deploy mode strips every teacher/truth tensor before the canonical forward call.
    This prevents P/L geometry or D/F labels from crossing the deployment boundary
    even if a caller accidentally supplies them.
    """
    inference_batch = _deploy_only_batch(batch) if mode == "deploy" else batch
    result = canonical_e2e_forward(
        model,
        inference_batch,
        mode=mode,
        deploy_plane_symmetry_tta=bool(deploy_plane_symmetry_tta),
    )
    if mode in {"oracle", "reference"}:
        angle, offset = plane_errors(result, batch)
        result["P_normal_error_deg"] = angle
        result["P_offset_error_mm"] = offset
    result["shared_forward_api"] = "cbct_shared_e2e_inference_v2_20260810"
    result["forward_mode"] = mode
    return result

