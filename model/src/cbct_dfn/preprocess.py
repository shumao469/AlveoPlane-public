from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
from scipy.ndimage import map_coordinates

from .dicom_io import (
    crop_or_pad_center,
    estimate_background_value,
    read_image,
    resample_axis_aligned_roi,
    resample_isotropic,
    robust_normalize,
    sitk_to_numpy_zyx,
)
from .geometry import (
    choose_inplane_basis,
    continuous_index_to_physical,
    index_xyz_to_normalized,
    normalize_np,
    physical_to_continuous_index,
)


@dataclass
class PreparedImage:
    image_zyx: np.ndarray
    size_xyz: np.ndarray
    spacing_xyz_mm: np.ndarray
    origin_lps_mm: np.ndarray
    direction: np.ndarray


def image_geometry(image) -> dict[str, np.ndarray]:
    return {
        "size_xyz": np.asarray(image.GetSize(), dtype=np.int64),
        "spacing_xyz_mm": np.asarray(image.GetSpacing(), dtype=np.float64),
        "origin_lps_mm": np.asarray(image.GetOrigin(), dtype=np.float64),
        "direction": np.asarray(image.GetDirection(), dtype=np.float64).reshape(3, 3),
    }


def prepare_detector_image(image, spacing_mm: float, size_xyz: Iterable[int], *, background_value: float | None = None) -> tuple[PreparedImage, object]:
    background = estimate_background_value(image) if background_value is None else float(background_value)
    resampled = resample_isotropic(image, spacing_mm, default_value=background)
    fixed = crop_or_pad_center(resampled, size_xyz, default_value=background)
    arr = robust_normalize(sitk_to_numpy_zyx(fixed))[None]
    geom = image_geometry(fixed)
    return PreparedImage(arr, **geom), fixed


def prepare_tooth_roi(
    image,
    center_lps_mm: Iterable[float],
    size_xyz: Iterable[int],
    spacing_xyz_mm: Iterable[float],
    *,
    background_value: float | None = None,
) -> tuple[PreparedImage, object]:
    """Resample identically, optionally reusing a case-level background value."""
    background = estimate_background_value(image) if background_value is None else float(background_value)
    roi = resample_axis_aligned_roi(
        image,
        center_lps=center_lps_mm,
        size_xyz=size_xyz,
        spacing_xyz_mm=spacing_xyz_mm,
        default_value=background,
    )
    arr = robust_normalize(sitk_to_numpy_zyx(roi))[None]
    geom = image_geometry(roi)
    return PreparedImage(arr, **geom), roi


def physical_points_to_normalized_roi(points_lps: np.ndarray, roi_image) -> np.ndarray:
    geom = image_geometry(roi_image)
    idx = physical_to_continuous_index(
        points_lps,
        geom["origin_lps_mm"],
        geom["spacing_xyz_mm"],
        geom["direction"],
    )
    return index_xyz_to_normalized(idx, geom["size_xyz"])


def normalized_roi_to_physical(points_norm_xyz: np.ndarray, roi_image) -> np.ndarray:
    geom = image_geometry(roi_image)
    size = geom["size_xyz"].astype(np.float64)
    idx = (points_norm_xyz + 1.0) * np.maximum(size - 1.0, 1.0) / 2.0
    return continuous_index_to_physical(
        idx,
        geom["origin_lps_mm"],
        geom["spacing_xyz_mm"],
        geom["direction"],
    )


def extract_oblique_mpr(
    image,
    plane_point_lps: np.ndarray,
    plane_normal_lps: np.ndarray,
    longitudinal_hint_lps: np.ndarray | None,
    offsets_mm: Iterable[float],
    output_hw: tuple[int, int],
    pixel_spacing_xy_mm: tuple[float, float],
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """
    Extract oblique P-delta, P, P+delta slices from a SimpleITK image.

    Returns:
        image_shw: [S,H,W], robustly normalized
        geometry dict containing center/u/v/n and pixel spacing.
    """
    array = sitk_to_numpy_zyx(image, dtype=np.float32)
    size_xyz = np.asarray(image.GetSize(), dtype=np.int64)
    spacing_xyz = np.asarray(image.GetSpacing(), dtype=np.float64)
    origin = np.asarray(image.GetOrigin(), dtype=np.float64)
    direction = np.asarray(image.GetDirection(), dtype=np.float64).reshape(3, 3)

    u, v, n = choose_inplane_basis(plane_normal_lps, longitudinal_hint_lps)
    center = np.asarray(plane_point_lps, dtype=np.float64)
    h, w = output_hw
    sx, sy = pixel_spacing_xy_mm
    x_coords = (np.arange(w, dtype=np.float64) - (w - 1) / 2.0) * sx
    y_coords = (np.arange(h, dtype=np.float64) - (h - 1) / 2.0) * sy
    yy, xx = np.meshgrid(y_coords, x_coords, indexing="ij")

    slices = []
    for offset in offsets_mm:
        points = (
            center[None, None, :]
            + xx[..., None] * u[None, None, :]
            + yy[..., None] * v[None, None, :]
            + float(offset) * n[None, None, :]
        )
        idx_xyz = physical_to_continuous_index(points.reshape(-1, 3), origin, spacing_xyz, direction)
        coords_zyx = np.stack([idx_xyz[:, 2], idx_xyz[:, 1], idx_xyz[:, 0]], axis=0)
        sampled = map_coordinates(
            array,
            coords_zyx,
            order=1,
            mode="nearest",
            prefilter=False,
        ).reshape(h, w)
        slices.append(sampled)
    stack = robust_normalize(np.stack(slices, axis=0))
    return stack, {
        "center_lps_mm": center,
        "u_lps": u,
        "v_lps": v,
        "normal_lps": n,
        "pixel_spacing_xy_mm": np.asarray([sx, sy], dtype=np.float64),
        "offsets_mm": np.asarray(list(offsets_mm), dtype=np.float64),
    }


def physical_to_mpr_xy(
    points_lps: np.ndarray,
    center_lps: np.ndarray,
    u_lps: np.ndarray,
    v_lps: np.ndarray,
    output_hw: tuple[int, int],
    pixel_spacing_xy_mm: tuple[float, float],
) -> np.ndarray:
    points = np.asarray(points_lps, dtype=np.float64)
    diff = points - np.asarray(center_lps, dtype=np.float64)
    sx, sy = pixel_spacing_xy_mm
    h, w = output_hw
    x = diff @ np.asarray(u_lps) / sx + (w - 1) / 2.0
    y = diff @ np.asarray(v_lps) / sy + (h - 1) / 2.0
    return np.stack([x, y], axis=-1)


def mpr_xy_to_physical(
    points_xy: np.ndarray,
    center_lps: np.ndarray,
    u_lps: np.ndarray,
    v_lps: np.ndarray,
    output_hw: tuple[int, int],
    pixel_spacing_xy_mm: tuple[float, float],
) -> np.ndarray:
    points = np.asarray(points_xy, dtype=np.float64)
    h, w = output_hw
    sx, sy = pixel_spacing_xy_mm
    dx = (points[..., 0] - (w - 1) / 2.0) * sx
    dy = (points[..., 1] - (h - 1) / 2.0) * sy
    return (
        np.asarray(center_lps)
        + dx[..., None] * np.asarray(u_lps)
        + dy[..., None] * np.asarray(v_lps)
    )
