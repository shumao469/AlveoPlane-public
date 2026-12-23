from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from .config import deep_get
from .constants import ANTERIOR_FDI
from .dicom_io import read_dicom_series, read_image
from .geometry import (
    continuous_index_to_physical,
    endpoint_length_mm,
    soft_argmax_2d,
    soft_argmax_3d,
)
from .models import DFMPRModel, LPPlaneModel, ToothDetector3D
from .preprocess import (
    extract_oblique_mpr,
    mpr_xy_to_physical,
    normalized_roi_to_physical,
    prepare_detector_image,
    prepare_tooth_roi,
)
from .utils import load_checkpoint


def load_models(
    detector_checkpoint: str | Path,
    lp_checkpoint: str | Path,
    df_checkpoint: str | Path,
    config: dict[str, Any],
    device: torch.device,
):
    detector = ToothDetector3D(base=int(deep_get(config, "detector.base_channels", 16))).to(device)
    lp_model = LPPlaneModel(
        base=int(deep_get(config, "lp.base_channels", 24)),
        embedding_dim=int(deep_get(config, "lp.embedding_dim", 256)),
        max_offset_mm=float(deep_get(config, "lp.max_plane_offset_mm", 12.0)),
    ).to(device)
    df_model = DFMPRModel(base=int(deep_get(config, "df.base_channels", 32))).to(device)
    load_checkpoint(detector_checkpoint, detector, map_location=device)
    load_checkpoint(lp_checkpoint, lp_model, map_location=device)
    load_checkpoint(df_checkpoint, df_model, map_location=device)
    detector.eval()
    lp_model.eval()
    df_model.eval()
    return detector, lp_model, df_model


def load_case_image(path: str | Path):
    path = Path(path)
    if path.is_dir():
        image, _, _ = read_dicom_series(path)
        return image
    return read_image(path)


def _tensor(array: np.ndarray, device: torch.device) -> torch.Tensor:
    return torch.from_numpy(array.astype(np.float32, copy=False)).unsqueeze(0).to(device)


@torch.no_grad()
def run_case(
    image,
    detector: ToothDetector3D,
    lp_model: LPPlaneModel,
    df_model: DFMPRModel,
    config: dict[str, Any],
    device: torch.device,
    out_dir: str | Path | None = None,
) -> pd.DataFrame:
    detector_spacing = float(deep_get(config, "detector.spacing_mm", 0.8))
    detector_size = tuple(int(x) for x in deep_get(config, "detector.size_xyz", [192, 192, 192]))
    prepared, detector_sitk = prepare_detector_image(image, detector_spacing, detector_size)
    detector_input = _tensor(prepared.image_zyx, device)
    detector_logits = detector(detector_input)
    centers_xyz = soft_argmax_3d(detector_logits)[0].cpu().numpy()
    heat = torch.sigmoid(detector_logits)[0]
    anchor_conf = heat.flatten(1).amax(dim=1).cpu().numpy()
    anchors_lps = continuous_index_to_physical(
        centers_xyz,
        prepared.origin_lps_mm,
        prepared.spacing_xyz_mm,
        prepared.direction,
    )

    roi_size = tuple(int(x) for x in deep_get(config, "roi.size_xyz", [80, 80, 112]))
    roi_spacing = tuple(float(x) for x in deep_get(config, "roi.spacing_xyz_mm", [0.3, 0.3, 0.3]))
    mpr_hw = tuple(int(x) for x in deep_get(config, "mpr.output_hw", [192, 128]))
    pixel_spacing = tuple(float(x) for x in deep_get(config, "mpr.pixel_spacing_xy_mm", [0.15, 0.15]))
    offsets = [float(x) for x in deep_get(config, "mpr.adjacent_offsets_mm", [-0.2, 0.0, 0.2])]
    d_threshold = float(deep_get(config, "clinical.d_positive_threshold_mm", 2.0))
    f_prob_threshold = float(deep_get(config, "clinical.f_probability_threshold", 0.5))
    f_min_length = float(deep_get(config, "clinical.f_min_numerical_length_mm", 0.1))

    output_root = Path(out_dir) if out_dir else None
    if output_root:
        output_root.mkdir(parents=True, exist_ok=True)

    records = []
    for channel, tooth in enumerate(ANTERIOR_FDI):
        anchor = anchors_lps[channel]
        roi_prepared, roi_sitk = prepare_tooth_roi(
            image, anchor, roi_size, roi_spacing
        )
        lp_output = lp_model(_tensor(roi_prepared.image_zyx, device))
        l_norm = lp_output["l_endpoints_norm"][0].cpu().numpy()
        l_points_lps = normalized_roi_to_physical(l_norm, roi_sitk)
        l_direction = l_points_lps[1] - l_points_lps[0]
        normal = lp_output["p_normal_lps"][0].cpu().numpy()
        offset = float(lp_output["p_offset_mm"][0].cpu())
        plane_point = anchor + offset * normal
        # Canonical MPR center: L midpoint projected onto the predicted plane.
        l_mid = l_points_lps.mean(axis=0)
        signed = np.dot(l_mid - plane_point, normal)
        mpr_center = l_mid - signed * normal

        mpr_image, mpr_geom = extract_oblique_mpr(
            image,
            plane_point_lps=mpr_center,
            plane_normal_lps=normal,
            longitudinal_hint_lps=l_direction,
            offsets_mm=offsets,
            output_hw=mpr_hw,
            pixel_spacing_xy_mm=pixel_spacing,
        )
        df_out = df_model(_tensor(mpr_image, device))
        coords = soft_argmax_2d(df_out["endpoint_logits"])[0].cpu().numpy()
        class_prob = torch.sigmoid(df_out["class_logits"])[0].cpu().numpy()
        spacing_tensor = torch.tensor(pixel_spacing, dtype=torch.float32, device=device).unsqueeze(0)
        coord_tensor = torch.from_numpy(coords.astype(np.float32)).to(device).unsqueeze(0)
        d_len = float(endpoint_length_mm(coord_tensor[:, 0:2], spacing_tensor)[0].cpu())
        f_len = float(endpoint_length_mm(coord_tensor[:, 2:4], spacing_tensor)[0].cpu())
        d_positive = d_len > d_threshold
        f_positive = bool(class_prob[1] >= f_prob_threshold and f_len > f_min_length)
        if d_positive and f_positive:
            diagnosis = "D_and_F"
        elif d_positive:
            diagnosis = "D_only"
        elif f_positive:
            diagnosis = "F_only"
        else:
            diagnosis = "N"

        d_points_lps = mpr_xy_to_physical(
            coords[0:2], mpr_geom["center_lps_mm"], mpr_geom["u_lps"], mpr_geom["v_lps"],
            mpr_hw, pixel_spacing,
        )
        f_points_lps = mpr_xy_to_physical(
            coords[2:4], mpr_geom["center_lps_mm"], mpr_geom["u_lps"], mpr_geom["v_lps"],
            mpr_hw, pixel_spacing,
        )
        record = {
            "tooth_fdi": tooth,
            "detector_confidence": float(anchor_conf[channel]),
            "anchor_x_lps_mm": float(anchor[0]),
            "anchor_y_lps_mm": float(anchor[1]),
            "anchor_z_lps_mm": float(anchor[2]),
            "L_coronal_x_lps_mm": float(l_points_lps[0, 0]),
            "L_coronal_y_lps_mm": float(l_points_lps[0, 1]),
            "L_coronal_z_lps_mm": float(l_points_lps[0, 2]),
            "L_apical_x_lps_mm": float(l_points_lps[1, 0]),
            "L_apical_y_lps_mm": float(l_points_lps[1, 1]),
            "L_apical_z_lps_mm": float(l_points_lps[1, 2]),
            "P_normal_x_lps": float(normal[0]),
            "P_normal_y_lps": float(normal[1]),
            "P_normal_z_lps": float(normal[2]),
            "P_offset_mm": offset,
            "D_probability_aux": float(class_prob[0]),
            "F_probability": float(class_prob[1]),
            "D_length_mm": d_len,
            "F_length_mm": f_len if f_positive else 0.0,
            "D_positive": int(d_positive),
            "F_positive": int(f_positive),
            "diagnosis_state": diagnosis,
        }
        for prefix, points in (("D", d_points_lps), ("F", f_points_lps)):
            for i, endpoint in enumerate(("coronal", "apical")):
                for axis, value in zip(("x", "y", "z"), points[i]):
                    record[f"{prefix}_{endpoint}_{axis}_lps_mm"] = float(value)
        records.append(record)

        if output_root:
            np.savez_compressed(
                output_root / f"tooth_{tooth}_mpr_and_prediction.npz",
                mpr_image=mpr_image.astype(np.float32),
                endpoint_xy=coords.astype(np.float32),
                mpr_center_lps_mm=mpr_geom["center_lps_mm"],
                mpr_u_lps=mpr_geom["u_lps"],
                mpr_v_lps=mpr_geom["v_lps"],
                mpr_normal_lps=mpr_geom["normal_lps"],
                l_points_lps=l_points_lps,
                d_points_lps=d_points_lps,
                f_points_lps=f_points_lps,
                class_probability=class_prob,
            )

    result = pd.DataFrame(records)
    if output_root:
        result.to_csv(output_root / "tooth_predictions.csv", index=False, encoding="utf-8-sig")
        with open(output_root / "case_prediction.json", "w", encoding="utf-8") as f:
            json.dump(records, f, ensure_ascii=False, indent=2)
    return result
