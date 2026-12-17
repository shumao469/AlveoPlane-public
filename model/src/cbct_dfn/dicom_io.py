from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Iterable

import numpy as np

try:
    import SimpleITK as sitk
except ImportError as exc:  # pragma: no cover
    sitk = None


def require_sitk():
    if sitk is None:
        raise ImportError("SimpleITK is required. Install with: pip install SimpleITK")


def discover_dicom_files(case_dir: str | Path) -> list[Path]:
    return sorted(p for p in Path(case_dir).rglob("*") if p.is_file() and p.suffix.lower() == ".dcm")


def select_primary_series(dicom_dir: str | Path) -> tuple[list[str], str]:
    require_sitk()
    dicom_dir = Path(dicom_dir)
    series_ids = sitk.ImageSeriesReader.GetGDCMSeriesIDs(str(dicom_dir))
    if not series_ids:
        # Some vendors do not use .dcm extensions consistently. GDCM still
        # needs a directory, so callers should pass the folder containing files.
        raise RuntimeError(f"No DICOM series found in {dicom_dir}")
    candidates = []
    for uid in series_ids:
        files = sitk.ImageSeriesReader.GetGDCMSeriesFileNames(str(dicom_dir), uid)
        candidates.append((len(files), uid, list(files)))
    candidates.sort(reverse=True, key=lambda x: x[0])
    _, uid, files = candidates[0]
    return files, uid


def read_dicom_series(dicom_dir: str | Path):
    require_sitk()
    files, uid = select_primary_series(dicom_dir)
    reader = sitk.ImageSeriesReader()
    reader.SetFileNames(files)
    reader.MetaDataDictionaryArrayUpdateOn()
    reader.LoadPrivateTagsOn()
    image = reader.Execute()
    return image, uid, files


def find_dicom_container(case_dir: str | Path) -> Path:
    files = discover_dicom_files(case_dir)
    if not files:
        raise FileNotFoundError(f"No .dcm files below {case_dir}")
    parents = Counter(p.parent for p in files)
    return parents.most_common(1)[0][0]


def image_metadata(image) -> dict:
    return {
        "size_xyz": list(map(int, image.GetSize())),
        "spacing_xyz_mm": list(map(float, image.GetSpacing())),
        "origin_lps_mm": list(map(float, image.GetOrigin())),
        "direction": list(map(float, image.GetDirection())),
        "pixel_id": int(image.GetPixelID()),
    }


def write_image(image, path: str | Path) -> None:
    require_sitk()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    sitk.WriteImage(image, str(path), useCompression=True)


def read_image(path: str | Path):
    require_sitk()
    return sitk.ReadImage(str(path))


def sitk_to_numpy_zyx(image, dtype=np.float32) -> np.ndarray:
    require_sitk()
    return sitk.GetArrayFromImage(image).astype(dtype, copy=False)


def robust_normalize(array: np.ndarray, low_pct: float = 0.5, high_pct: float = 99.5) -> np.ndarray:
    array = np.asarray(array, dtype=np.float32)
    finite = array[np.isfinite(array)]
    if finite.size == 0:
        return np.zeros_like(array, dtype=np.float32)
    lo, hi = np.percentile(finite, [low_pct, high_pct])
    if hi <= lo:
        hi = lo + 1.0
    out = np.clip(array, lo, hi)
    out = (out - lo) / (hi - lo)
    return out.astype(np.float32)


def resample_isotropic(image, spacing_mm: float, interpolator=None, default_value: float = 0.0):
    require_sitk()
    if interpolator is None:
        interpolator = sitk.sitkLinear
    old_spacing = np.asarray(image.GetSpacing(), dtype=np.float64)
    old_size = np.asarray(image.GetSize(), dtype=np.int64)
    new_spacing = np.array([spacing_mm] * 3, dtype=np.float64)
    new_size = np.maximum(np.round(old_size * old_spacing / new_spacing).astype(int), 1)
    return sitk.Resample(
        image,
        [int(x) for x in new_size],
        sitk.Transform(),
        interpolator,
        image.GetOrigin(),
        tuple(new_spacing),
        image.GetDirection(),
        default_value,
        image.GetPixelID(),
    )


def crop_or_pad_center(image, output_size_xyz: Iterable[int], default_value: float = 0.0):
    """
    Center crop/pad an image while preserving physical coordinates.
    """
    require_sitk()
    output_size = np.asarray(list(output_size_xyz), dtype=int)
    input_size = np.asarray(image.GetSize(), dtype=int)
    start = np.floor((input_size - output_size) / 2.0).astype(int)
    crop_start = np.maximum(start, 0)
    crop_end = np.minimum(start + output_size, input_size)
    crop_size = np.maximum(crop_end - crop_start, 1)
    cropped = sitk.RegionOfInterest(
        image,
        [int(x) for x in crop_size],
        [int(x) for x in crop_start],
    )
    lower_pad = np.maximum(-start, 0)
    upper_pad = np.maximum((start + output_size) - input_size, 0)
    if np.any(lower_pad) or np.any(upper_pad):
        cropped = sitk.ConstantPad(
            cropped,
            [int(x) for x in lower_pad],
            [int(x) for x in upper_pad],
            float(default_value),
        )
    return cropped


def resample_axis_aligned_roi(
    image,
    center_lps: Iterable[float],
    size_xyz: Iterable[int],
    spacing_xyz_mm: Iterable[float],
    default_value: float = 0.0,
):
    """
    Resample an axis-aligned LPS ROI. Output direction is identity.
    """
    require_sitk()
    center = np.asarray(center_lps, dtype=np.float64)
    size = np.asarray(list(size_xyz), dtype=int)
    spacing = np.asarray(list(spacing_xyz_mm), dtype=np.float64)
    physical_extent = (size - 1) * spacing
    origin = center - physical_extent / 2.0
    return sitk.Resample(
        image,
        [int(x) for x in size],
        sitk.Transform(),
        sitk.sitkLinear,
        tuple(origin),
        tuple(spacing),
        tuple(np.eye(3).reshape(-1)),
        float(default_value),
        image.GetPixelID(),
    )


def estimate_background_value(image) -> float:
    arr = sitk_to_numpy_zyx(image, dtype=np.float32)
    border = np.concatenate([
        arr[0].ravel(), arr[-1].ravel(),
        arr[:, 0].ravel(), arr[:, -1].ravel(),
        arr[:, :, 0].ravel(), arr[:, :, -1].ravel(),
    ])
    return float(np.percentile(border, 5))
