from __future__ import annotations

import base64
import hashlib
import html
import json
import math
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd
import torch

from cbct_dfn.config import deep_get
from cbct_dfn.constants import ANTERIOR_FDI
from cbct_dfn.geometry import (
    continuous_index_to_physical,
    soft_argmax_2d,
    soft_argmax_3d,
)
from cbct_dfn.dicom_io import (
    find_dicom_container,
    image_metadata,
    read_dicom_series,
    read_image,
)
from cbct_dfn.poststep4 import batched_endpoint_length_mm, diagnostic_state
from cbct_dfn.poststep4_models import build_detector, build_e2e_model
from cbct_dfn.preprocess import (
    mpr_xy_to_physical,
    normalized_roi_to_physical,
    prepare_detector_image,
    prepare_tooth_roi,
)


EPS = 1e-8


SUPPORTED_IMAGE_SUFFIXES = {
    ".nii",
    ".nii.gz",
    ".mha",
    ".mhd",
    ".nrrd",
}


def _suffix_key(path: Path) -> str:
    name = path.name.lower()
    if name.endswith(".nii.gz"):
        return ".nii.gz"
    return path.suffix.lower()


def discover_case_layout(path: str | Path) -> dict[str, Any]:
    """
    Inspect a case input without using any annotation as model input.

    A case directory may contain nested folders such as:
      NEW_CASE_001/
        CBCT原始文件/**/*.dcm
        标记文件/**/*.json

    The largest directory-level collection of .dcm files is selected as the
    DICOM container. JSON files are inventoried for provenance/QC only and are
    never used by the automatic model.
    """
    root = Path(path).expanduser().resolve()
    if not root.exists():
        raise FileNotFoundError(f"Case input does not exist: {root}")

    if root.is_file():
        suffix = _suffix_key(root)
        if suffix not in SUPPORTED_IMAGE_SUFFIXES:
            raise ValueError(
                f"Unsupported image file: {root}. Supported: "
                f"{sorted(SUPPORTED_IMAGE_SUFFIXES)}"
            )
        return {
            "input_path": str(root),
            "input_type": "image_file",
            "selected_image_file": str(root),
            "selected_dicom_container": None,
            "dicom_file_count": 0,
            "json_file_count": 0,
            "json_files": [],
        }

    dicom_files = sorted(
        p for p in root.rglob("*")
        if p.is_file() and p.suffix.lower() == ".dcm"
    )
    json_files = sorted(
        p for p in root.rglob("*")
        if p.is_file() and p.suffix.lower() == ".json"
    )
    image_files = sorted(
        p for p in root.rglob("*")
        if p.is_file() and _suffix_key(p) in SUPPORTED_IMAGE_SUFFIXES
    )

    if dicom_files:
        container = find_dicom_container(root)
        selected_count = sum(1 for p in dicom_files if p.parent == container)
        return {
            "input_path": str(root),
            "input_type": "nested_dicom_case",
            "selected_image_file": None,
            "selected_dicom_container": str(container),
            "dicom_file_count": len(dicom_files),
            "selected_container_dicom_count": selected_count,
            "json_file_count": len(json_files),
            "json_files": [
                str(p.relative_to(root)) for p in json_files
            ],
        }

    if len(image_files) == 1:
        return {
            "input_path": str(root),
            "input_type": "single_image_below_case",
            "selected_image_file": str(image_files[0]),
            "selected_dicom_container": None,
            "dicom_file_count": 0,
            "json_file_count": len(json_files),
            "json_files": [
                str(p.relative_to(root)) for p in json_files
            ],
        }

    if len(image_files) > 1:
        raise RuntimeError(
            f"No DICOM files were found below {root}, and multiple image files "
            f"were found. Pass the intended image file directly: "
            f"{[str(p) for p in image_files[:20]]}"
        )

    raise RuntimeError(
        f"No DICOM (.dcm) series or supported image file was found below {root}. "
        "The directory may be mounted incorrectly, may contain compressed files, "
        "or the DICOM files may not use the .dcm extension."
    )


def load_case_image_recursive(
    path: str | Path,
) -> tuple[Any, dict[str, Any]]:
    """
    Load a NIfTI/MHA/NRRD image or a nested DICOM case directory.

    JSON markups are not used for prediction. They are only listed in the
    returned inventory so the report can state what was present.
    """
    inventory = discover_case_layout(path)
    if inventory["selected_image_file"]:
        image = read_image(inventory["selected_image_file"])
        inventory["image_metadata"] = image_metadata(image)
        return image, inventory

    container = inventory["selected_dicom_container"]
    image, uid, files = read_dicom_series(container)
    inventory["selected_series_uid"] = uid
    inventory["selected_series_file_count"] = len(files)
    inventory["image_metadata"] = image_metadata(image)
    return image, inventory


@dataclass(frozen=True)
class FoldPaths:
    fold: int
    detector_checkpoint: Path
    e2e_checkpoint: Path


def sha256_file(path: str | Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    path = Path(path)
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def resolve_fold_paths(
    work_root: str | Path,
    folds: Iterable[int] = range(5),
    detector_tag: str = "detector_v2_peakfix",
    e2e_tag: str = "e2e",
) -> list[FoldPaths]:
    root = Path(work_root)
    paths = []
    for fold in folds:
        detector = root / f"models/fold{fold}_{detector_tag}/best.pt"
        e2e = root / f"models/fold{fold}_{e2e_tag}/best.pt"
        missing = [str(p) for p in (detector, e2e) if not p.is_file()]
        if missing:
            raise FileNotFoundError(
                f"Fold {fold} deployment checkpoints are incomplete: {missing}"
            )
        paths.append(FoldPaths(int(fold), detector, e2e))
    return paths


def align_and_average_normals(normals: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    normals = np.asarray(normals, dtype=float)
    if normals.ndim != 2 or normals.shape[1] != 3:
        raise ValueError(f"Expected [N,3] normals, got {normals.shape}")
    lengths = np.linalg.norm(normals, axis=1, keepdims=True)
    normals = normals / np.clip(lengths, EPS, None)
    reference = normals[0]
    signs = np.where((normals @ reference)[:, None] < 0, -1.0, 1.0)
    aligned = normals * signs
    mean = aligned.mean(axis=0)
    mean /= max(np.linalg.norm(mean), EPS)
    angles = np.degrees(
        np.arccos(np.clip(np.abs(aligned @ mean), -1.0, 1.0))
    )
    return mean, angles


def _float(value: Any, default: float = float("nan")) -> float:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return default
    return out if np.isfinite(out) else default


def _tensor(array: np.ndarray, device: torch.device) -> torch.Tensor:
    return (
        torch.from_numpy(array.astype(np.float32, copy=False))
        .unsqueeze(0)
        .to(device)
    )


@torch.no_grad()
def infer_case_one_fold(
    image: Any,
    *,
    fold: int,
    config: dict[str, Any],
    detector_checkpoint: str | Path,
    e2e_checkpoint: str | Path,
    device: torch.device,
    keep_artifacts: bool = False,
) -> tuple[pd.DataFrame, dict[int, dict[str, np.ndarray]]]:
    detector = build_detector(config, detector_checkpoint, device)
    e2e = build_e2e_model(config, e2e_checkpoint, device)

    detector_spacing = float(deep_get(config, "detector.spacing_mm", 1.0))
    detector_size = tuple(
        int(x) for x in deep_get(config, "detector.size_xyz", [160, 160, 160])
    )
    prepared, _ = prepare_detector_image(
        image, detector_spacing, detector_size
    )
    detector_input = _tensor(prepared.image_zyx, device)
    detector_logits = detector(detector_input).float()
    centers_xyz = soft_argmax_3d(detector_logits)[0].cpu().numpy()
    anchor_conf = (
        torch.sigmoid(detector_logits)
        .flatten(start_dim=2)
        .amax(dim=-1)[0]
        .cpu()
        .numpy()
    )
    anchors_lps = continuous_index_to_physical(
        centers_xyz,
        prepared.origin_lps_mm,
        prepared.spacing_xyz_mm,
        prepared.direction,
    )

    roi_size = tuple(
        int(x) for x in deep_get(config, "roi.size_xyz", [80, 80, 112])
    )
    roi_spacing = tuple(
        float(x)
        for x in deep_get(
            config, "roi.spacing_xyz_mm", [0.3, 0.3, 0.3]
        )
    )
    mpr_hw = tuple(
        int(x) for x in deep_get(config, "mpr.output_hw", [192, 128])
    )
    pixel_spacing = tuple(
        float(x)
        for x in deep_get(
            config, "mpr.pixel_spacing_xy_mm", [0.15, 0.15]
        )
    )
    d_threshold = float(
        deep_get(config, "clinical.d_positive_threshold_mm", 2.0)
    )
    f_threshold = float(
        deep_get(config, "clinical.f_probability_threshold", 0.5)
    )
    f_min_length = float(
        deep_get(config, "clinical.f_min_numerical_length_mm", 0.1)
    )

    roi_half = (
        torch.tensor(
            (np.asarray(roi_size, dtype=float) - 1.0)
            * np.asarray(roi_spacing, dtype=float)
            / 2.0,
            dtype=torch.float32,
            device=device,
        )
        .view(1, 3)
    )
    spacing_tensor = torch.tensor(
        [pixel_spacing], dtype=torch.float32, device=device
    )

    rows: list[dict[str, Any]] = []
    artifacts: dict[int, dict[str, np.ndarray]] = {}

    for channel, tooth in enumerate(ANTERIOR_FDI):
        anchor = anchors_lps[channel]
        roi_prepared, roi_sitk = prepare_tooth_roi(
            image, anchor, roi_size, roi_spacing
        )
        roi_tensor = _tensor(roi_prepared.image_zyx, device)
        output = e2e(
            roi_tensor,
            roi_half,
            teacher_forcing=1.0,
        )

        coords = (
            soft_argmax_2d(output["df"]["endpoint_logits"].float())[0]
            .cpu()
            .numpy()
        )
        probabilities = (
            torch.sigmoid(output["df"]["class_logits"].float())[0]
            .cpu()
            .numpy()
        )
        coord_tensor = (
            torch.from_numpy(coords.astype(np.float32))
            .unsqueeze(0)
            .to(device)
        )
        d_length = float(
            batched_endpoint_length_mm(
                coord_tensor[:, 0:2], spacing_tensor
            )[0].cpu()
        )
        f_length = float(
            batched_endpoint_length_mm(
                coord_tensor[:, 2:4], spacing_tensor
            )[0].cpu()
        )
        d_positive = int(d_length > d_threshold)
        f_positive = int(
            probabilities[1] >= f_threshold and f_length > f_min_length
        )

        lp = output["lp"]
        geometry = output["geometry"]
        l_norm = lp["l_endpoints_norm"][0].float().cpu().numpy()
        l_points_lps = normalized_roi_to_physical(l_norm, roi_sitk)

        normal = (
            geometry["sample_normal"][0].float().cpu().numpy()
        )
        offset_mm = float(
            geometry["sample_offset_mm"][0].float().cpu()
        )
        center_relative_mm = (
            geometry["sample_center_mm"][0].float().cpu().numpy()
        )
        u_lps = geometry["sample_u"][0].float().cpu().numpy()
        v_lps = geometry["sample_v"][0].float().cpu().numpy()
        center_lps = anchor + center_relative_mm

        d_points_lps = mpr_xy_to_physical(
            coords[0:2],
            center_lps,
            u_lps,
            v_lps,
            mpr_hw,
            pixel_spacing,
        )
        f_points_lps = mpr_xy_to_physical(
            coords[2:4],
            center_lps,
            u_lps,
            v_lps,
            mpr_hw,
            pixel_spacing,
        )

        row: dict[str, Any] = {
            "fold": int(fold),
            "tooth_fdi": int(tooth),
            "detector_confidence": float(anchor_conf[channel]),
            "anchor_x_lps_mm": float(anchor[0]),
            "anchor_y_lps_mm": float(anchor[1]),
            "anchor_z_lps_mm": float(anchor[2]),
            "P_normal_x_lps": float(normal[0]),
            "P_normal_y_lps": float(normal[1]),
            "P_normal_z_lps": float(normal[2]),
            "P_offset_mm": offset_mm,
            "D_aux_probability": float(probabilities[0]),
            "F_probability": float(probabilities[1]),
            "D_length_mm": d_length,
            "F_length_mm": f_length,
            "D_positive": d_positive,
            "F_positive": f_positive,
            "diagnosis_state": diagnostic_state(
                d_positive, f_positive
            ),
        }
        for prefix, points in (
            ("L", l_points_lps),
            ("D", d_points_lps),
            ("F", f_points_lps),
        ):
            endpoint_names = (
                ("coronal", "apical")
                if prefix != "L"
                else ("coronal", "apical")
            )
            for endpoint_index, endpoint in enumerate(endpoint_names):
                for axis_index, axis in enumerate(("x", "y", "z")):
                    row[
                        f"{prefix}_{endpoint}_{axis}_lps_mm"
                    ] = float(points[endpoint_index, axis_index])
        rows.append(row)

        if keep_artifacts:
            artifacts[int(tooth)] = {
                "mpr": output["mpr"][0].float().cpu().numpy(),
                "endpoint_xy": coords.astype(np.float32),
                "center_lps_mm": center_lps.astype(np.float32),
                "u_lps": u_lps.astype(np.float32),
                "v_lps": v_lps.astype(np.float32),
                "normal_lps": normal.astype(np.float32),
                "l_points_lps": l_points_lps.astype(np.float32),
                "d_points_lps": d_points_lps.astype(np.float32),
                "f_points_lps": f_points_lps.astype(np.float32),
                "class_probability": probabilities.astype(np.float32),
            }

    del detector
    del e2e
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return pd.DataFrame(rows), artifacts


def _endpoint_columns(prefix: str) -> list[str]:
    return [
        f"{prefix}_{endpoint}_{axis}_lps_mm"
        for endpoint in ("coronal", "apical")
        for axis in ("x", "y", "z")
    ]


def aggregate_fivefold_predictions(
    fold_predictions: pd.DataFrame,
    *,
    d_threshold_mm: float,
    f_threshold: float,
    f_min_length_mm: float,
    disagreement_threshold: float = 0.8,
    d_uncertainty_mm: float = 1.0,
    f_uncertainty: float = 0.15,
    p_angle_uncertainty_deg: float = 8.0,
) -> pd.DataFrame:
    required = {"fold", "tooth_fdi", "D_length_mm", "F_probability"}
    missing = required - set(fold_predictions.columns)
    if missing:
        raise ValueError(f"Missing prediction columns: {sorted(missing)}")

    rows: list[dict[str, Any]] = []
    for tooth, group in fold_predictions.groupby("tooth_fdi", sort=True):
        normals = group[
            [
                "P_normal_x_lps",
                "P_normal_y_lps",
                "P_normal_z_lps",
            ]
        ].to_numpy(float)
        mean_normal, p_angles = align_and_average_normals(normals)

        d_length = pd.to_numeric(
            group["D_length_mm"], errors="coerce"
        ).to_numpy(float)
        f_length = pd.to_numeric(
            group["F_length_mm"], errors="coerce"
        ).to_numpy(float)
        f_probability = pd.to_numeric(
            group["F_probability"], errors="coerce"
        ).to_numpy(float)
        d_aux = pd.to_numeric(
            group["D_aux_probability"], errors="coerce"
        ).to_numpy(float)
        diagnoses = group["diagnosis_state"].astype(str).to_numpy()

        d_mean = float(np.nanmean(d_length))
        f_mean = float(np.nanmean(f_length))
        f_prob_mean = float(np.nanmean(f_probability))
        d_positive = int(d_mean > d_threshold_mm)
        f_positive = int(
            f_prob_mean >= f_threshold
            and f_mean > f_min_length_mm
        )
        diagnosis = diagnostic_state(d_positive, f_positive)
        agreement = float(np.mean(diagnoses == diagnosis))

        review_reasons: list[str] = []
        if agreement < disagreement_threshold:
            review_reasons.append("fold_diagnosis_disagreement")
        if float(np.nanstd(d_length, ddof=0)) > d_uncertainty_mm:
            review_reasons.append("high_D_length_uncertainty")
        if float(np.nanstd(f_probability, ddof=0)) > f_uncertainty:
            review_reasons.append("high_F_probability_uncertainty")
        if float(np.nanmax(p_angles)) > p_angle_uncertainty_deg:
            review_reasons.append("high_P_plane_uncertainty")
        if abs(d_mean - d_threshold_mm) <= 0.3:
            review_reasons.append("D_near_2mm_threshold")
        if abs(f_prob_mean - f_threshold) <= 0.1:
            review_reasons.append("F_near_probability_threshold")

        row: dict[str, Any] = {
            "tooth_fdi": int(tooth),
            "fold_count": int(len(group)),
            "detector_confidence_mean": float(
                pd.to_numeric(
                    group["detector_confidence"], errors="coerce"
                ).mean()
            ),
            "detector_confidence_min": float(
                pd.to_numeric(
                    group["detector_confidence"], errors="coerce"
                ).min()
            ),
            "P_normal_x_lps": float(mean_normal[0]),
            "P_normal_y_lps": float(mean_normal[1]),
            "P_normal_z_lps": float(mean_normal[2]),
            "P_normal_fold_angle_mean_deg": float(
                np.nanmean(p_angles)
            ),
            "P_normal_fold_angle_max_deg": float(
                np.nanmax(p_angles)
            ),
            "P_offset_mm_mean": float(
                pd.to_numeric(
                    group["P_offset_mm"], errors="coerce"
                ).mean()
            ),
            "P_offset_mm_std": float(
                pd.to_numeric(
                    group["P_offset_mm"], errors="coerce"
                ).std(ddof=0)
            ),
            "D_aux_probability_mean": float(np.nanmean(d_aux)),
            "D_length_mm_mean": d_mean,
            "D_length_mm_median": float(np.nanmedian(d_length)),
            "D_length_mm_std": float(np.nanstd(d_length, ddof=0)),
            "F_probability_mean": f_prob_mean,
            "F_probability_std": float(
                np.nanstd(f_probability, ddof=0)
            ),
            "F_length_mm_mean": f_mean,
            "F_length_mm_median": float(np.nanmedian(f_length)),
            "F_length_mm_std": float(np.nanstd(f_length, ddof=0)),
            "D_positive": d_positive,
            "F_positive": f_positive,
            "diagnosis_state": diagnosis,
            "fold_diagnosis_agreement": agreement,
            "manual_review": int(bool(review_reasons)),
            "review_reasons": ";".join(review_reasons),
        }

        for prefix in ("anchor",):
            for axis in ("x", "y", "z"):
                col = f"{prefix}_{axis}_lps_mm"
                row[col] = float(
                    pd.to_numeric(group[col], errors="coerce").mean()
                )
        for prefix in ("L", "D", "F"):
            for col in _endpoint_columns(prefix):
                row[col] = float(
                    pd.to_numeric(group[col], errors="coerce").mean()
                )

        # Choose one representative fold for the visual report.
        distance = (
            np.abs(d_length - d_mean)
            / max(float(np.nanstd(d_length)), 0.25)
            + np.abs(f_probability - f_prob_mean)
            / max(float(np.nanstd(f_probability)), 0.05)
            + p_angles / max(float(np.nanstd(p_angles)), 2.0)
        )
        row["representative_fold"] = int(
            group.iloc[int(np.nanargmin(distance))]["fold"]
        )
        rows.append(row)
    return pd.DataFrame(rows)


def render_tooth_qc_png(
    mpr: np.ndarray,
    endpoint_xy: np.ndarray,
    *,
    tooth_fdi: int,
    diagnosis: str,
    d_length_mm: float,
    f_length_mm: float,
    f_probability: float | None = None,
    d_positive: bool | None = None,
    f_positive: bool | None = None,
    d_threshold_mm: float = 2.0,
    f_threshold: float = 0.5,
    review_reasons: str = "",
) -> bytes:
    """
    Render clinically interpretable QC.

    F endpoint geometry is unsupervised on F-negative teeth and is therefore
    hidden when F is predicted negative. The FDI label is included in the PNG
    title rather than added as an external HTML caption.
    """
    import matplotlib.pyplot as plt

    mpr = np.asarray(mpr)
    if mpr.ndim == 4 and mpr.shape[0] == 1:
        mpr = mpr[0]
    if mpr.ndim != 3:
        raise ValueError(f"Expected [3,H,W] MPR, got {mpr.shape}")

    d_positive = (
        bool(d_length_mm > d_threshold_mm)
        if d_positive is None
        else bool(d_positive)
    )
    if f_positive is None:
        f_positive = bool(
            f_probability is not None and f_probability >= f_threshold
        )

    fig, axes = plt.subplots(1, 3, figsize=(10.5, 4.2))
    plane_names = ("P−δ", "P", "P+δ")
    for index, axis in enumerate(axes):
        axis.imshow(mpr[index], cmap="gray")
        axis.set_title(plane_names[index])
        axis.axis("off")
        if index == 1:
            points = np.asarray(endpoint_xy)
            axis.plot(
                points[0:2, 0],
                points[0:2, 1],
                marker="o",
                linewidth=1.5,
                label=f"D {'+' if d_positive else '−'}",
            )
            if f_positive:
                axis.plot(
                    points[2:4, 0],
                    points[2:4, 1],
                    marker="s",
                    linewidth=1.5,
                    label="F +",
                )
            axis.legend(loc="lower right")

    f_text = (
        f"F+ p={f_probability:.2f}, L={f_length_mm:.2f} mm"
        if f_positive and f_probability is not None
        else (
            f"F− p={f_probability:.2f}; endpoints hidden"
            if f_probability is not None
            else "F−; endpoints hidden"
        )
    )
    title = (
        f"FDI {tooth_fdi} | {diagnosis} | "
        f"D{'+' if d_positive else '−'} L={d_length_mm:.2f} mm | "
        f"{f_text}"
    )
    if review_reasons:
        title += f"\nReview: {review_reasons}"
    fig.suptitle(title)
    fig.tight_layout()
    buffer = BytesIO()
    fig.savefig(buffer, format="png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    return buffer.getvalue()



def dataframe_html(
    frame: pd.DataFrame,
    *,
    columns: list[str] | None = None,
    decimals: int = 3,
) -> str:
    if columns is not None:
        columns = [c for c in columns if c in frame.columns]
        frame = frame[columns].copy()
    formatters: dict[str, Any] = {}
    for column in frame.columns:
        if pd.api.types.is_float_dtype(frame[column]):
            formatters[column] = (
                lambda value, d=decimals: ""
                if pd.isna(value)
                else f"{value:.{d}f}"
            )
    return frame.to_html(
        index=False,
        border=0,
        escape=True,
        formatters=formatters,
        classes="data-table",
    )


def image_bytes_to_data_uri(data: bytes) -> str:
    return "data:image/png;base64," + base64.b64encode(data).decode("ascii")


def write_case_html_report(
    out_path: str | Path,
    *,
    case_id: str,
    ensemble: pd.DataFrame,
    qc_images: dict[int, bytes],
    model_registry: dict[str, Any] | None = None,
    input_inventory: dict[str, Any] | None = None,
) -> None:
    out_path = Path(out_path)
    rows = ensemble.copy()
    columns = [
        "tooth_fdi",
        "diagnosis_state",
        "D_length_mm_mean",
        "F_length_mm_mean",
        "F_probability_mean",
        "fold_diagnosis_agreement",
        "P_normal_fold_angle_max_deg",
        "manual_review",
        "review_reasons",
    ]
    table = dataframe_html(rows, columns=columns)
    gallery = []
    for tooth in sorted(qc_images):
        uri = image_bytes_to_data_uri(qc_images[tooth])
        gallery.append(
            f'<figure><img src="{uri}" alt="FDI {tooth} prediction"></figure>'
        )
    inventory_text = (
        html.escape(json.dumps(input_inventory, ensure_ascii=False, indent=2))
        if input_inventory
        else "Not embedded."
    )
    registry_text = (
        html.escape(
            json.dumps(model_registry, ensure_ascii=False, indent=2)
        )
        if model_registry
        else "Not embedded."
    )
    content = f"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>CBCT D/F prediction report — {html.escape(case_id)}</title>
<style>
body {{ font-family: Arial, "Microsoft YaHei", sans-serif; margin: 2rem;
       color: #222; max-width: 1500px; }}
h1, h2 {{ margin-top: 1.5rem; }}
.notice {{ padding: 1rem; border: 1px solid #aaa; border-radius: 8px;
           background: #f6f6f6; }}
.data-table {{ border-collapse: collapse; width: 100%; font-size: 0.9rem; }}
.data-table th, .data-table td {{ border: 1px solid #ccc; padding: .45rem;
                                 text-align: left; }}
.data-table th {{ background: #f0f0f0; }}
.gallery {{ display: grid; grid-template-columns: repeat(auto-fit,minmax(360px,1fr));
            gap: 1rem; }}
figure {{ margin: 0; border: 1px solid #ccc; border-radius: 8px; padding: .5rem; }}
figure img {{ width: 100%; height: auto; display: block; }}
figcaption {{ padding-top: .4rem; font-weight: 600; }}
pre {{ white-space: pre-wrap; overflow-wrap: anywhere; background: #f6f6f6;
       padding: 1rem; border-radius: 8px; }}
</style>
</head>
<body>
<h1>CBCT牙槽骨开裂/开窗模型报告</h1>
<p><strong>Case:</strong> {html.escape(case_id)}</p>
<div class="notice">
本报告为研究用途。结果来自五折模型集成，不应替代口腔影像专家诊断。
低一致性、阈值附近或平面不确定的牙位已标记为需要人工复核。
</div>
<h2>12颗前牙预测</h2>
{table}
<h2>三平面MPR与端点预测</h2>
<div class="gallery">{''.join(gallery)}</div>
<h2>输入数据清单</h2>
<pre>{inventory_text}</pre>
<p>目录内的JSON标记文件仅被列入清单，未参与自动预测。</p>
<h2>模型注册信息</h2>
<pre>{registry_text}</pre>
</body>
</html>"""
    out_path.write_text(content, encoding="utf-8")


def pseudonymize_case_id(case_id: Any, salt: str) -> str:
    raw = f"{salt}|{case_id}".encode("utf-8")
    return "case_" + hashlib.sha256(raw).hexdigest()[:12]
