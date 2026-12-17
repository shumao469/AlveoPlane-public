from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch

from cbct_dfn.advanced_models import LPDFEndToEndModel, MPRSpec
from cbct_dfn.config import deep_get
from cbct_dfn.models import DFMPRModel, LPPlaneModel, ToothDetector3D
from cbct_dfn.utils import load_checkpoint


def build_e2e_model(config: dict, checkpoint: str | Path, device: torch.device) -> LPDFEndToEndModel:
    spec = MPRSpec(
        output_hw=tuple(int(x) for x in deep_get(config, "mpr.output_hw", [192, 128])),
        pixel_spacing_xy_mm=tuple(float(x) for x in deep_get(config, "mpr.pixel_spacing_xy_mm", [0.15, 0.15])),
        offsets_mm=tuple(float(x) for x in deep_get(config, "mpr.adjacent_offsets_mm", [-0.2, 0.0, 0.2])),
    )
    lp = LPPlaneModel(
        base=int(deep_get(config, "lp.base_channels", 24)),
        embedding_dim=int(deep_get(config, "lp.embedding_dim", 256)),
        max_offset_mm=float(deep_get(config, "lp.max_plane_offset_mm", 12.0)),
    )
    df = DFMPRModel(base=int(deep_get(config, "df.base_channels", 32)))
    model = LPDFEndToEndModel(lp, df, spec).to(device)
    load_checkpoint(checkpoint, model, map_location=device)
    model.eval()
    return model


def build_detector(config: dict, checkpoint: str | Path, device: torch.device) -> ToothDetector3D:
    model = ToothDetector3D(base=int(deep_get(config, "detector.base_channels", 8))).to(device)
    load_checkpoint(checkpoint, model, map_location=device)
    model.eval()
    return model
