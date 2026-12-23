from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from .constants import ANTERIOR_FDI, FDI_TO_CHANNEL
from .dicom_io import read_image, robust_normalize, sitk_to_numpy_zyx
from .geometry import gaussian_heatmap_2d, gaussian_heatmap_3d


def _npz_scalar(value):
    if isinstance(value, np.ndarray) and value.shape == ():
        return value.item()
    return value


class DetectorDataset(Dataset):
    """
    Whole-volume dataset. Prepared samples are .npz files containing:
      image: [1,D,H,W]
      centers_xyz: [12,3] voxel coordinates
      center_mask: [12]
      spacing_xyz_mm: [3]
      origin_lps_mm: [3]
      direction: [9]
    """

    def __init__(
        self,
        manifest_csv: str | Path,
        split: str,
        fold: int,
        sigma_vox: float = 2.0,
        augment: bool = False,
    ):
        df = pd.read_csv(manifest_csv)
        if "fold" in df.columns:
            if split == "train":
                df = df[df["fold"] != fold]
            else:
                df = df[df["fold"] == fold]
        self.df = df.reset_index(drop=True)
        self.sigma_vox = float(sigma_vox)
        self.augment = augment

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor | str]:
        row = self.df.iloc[index]
        data = np.load(row["sample_path"], allow_pickle=False)
        image = data["image"].astype(np.float32)
        centers = data["centers_xyz"].astype(np.float32)
        mask = data["center_mask"].astype(np.float32)
        _, d, h, w = image.shape
        heatmaps = np.zeros((len(ANTERIOR_FDI), d, h, w), dtype=np.float32)
        for c in range(len(ANTERIOR_FDI)):
            if mask[c] > 0:
                heatmaps[c] = gaussian_heatmap_3d((d, h, w), centers[c], self.sigma_vox)
        if self.augment:
            scale = np.random.uniform(0.9, 1.1)
            shift = np.random.uniform(-0.05, 0.05)
            image = np.clip(image * scale + shift, 0.0, 1.0)
            if np.random.rand() < 0.3:
                image += np.random.normal(0.0, 0.015, image.shape).astype(np.float32)
        return {
            "image": torch.from_numpy(image),
            "heatmap": torch.from_numpy(heatmaps),
            "center_mask": torch.from_numpy(mask),
            "centers_xyz": torch.from_numpy(centers),
            "case_id": str(row["case_id"]),
        }


class LPDataset(Dataset):
    """
    Tooth ROI dataset. Each .npz includes:
      image: [1,D,H,W]
      l_endpoints_norm: [2,3]
      l_mask: scalar
      p_normal_lps: [3]
      p_offset_mm: scalar
      p_mask: scalar
      roi_center_lps_mm, roi_size_xyz, roi_spacing_xyz_mm, roi_origin_lps_mm
    """

    def __init__(self, manifest_csv: str | Path, split: str, fold: int, augment: bool = False):
        df = pd.read_csv(manifest_csv)
        if "fold" in df.columns:
            df = df[df["fold"] != fold] if split == "train" else df[df["fold"] == fold]
        self.df = df.reset_index(drop=True)
        self.augment = augment

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor | str | int]:
        row = self.df.iloc[index]
        data = np.load(row["sample_path"], allow_pickle=False)
        image = data["image"].astype(np.float32)
        if self.augment:
            image = np.clip(
                image * np.random.uniform(0.9, 1.1) + np.random.uniform(-0.05, 0.05),
                0.0,
                1.0,
            )
            if np.random.rand() < 0.3:
                image += np.random.normal(0.0, 0.01, image.shape).astype(np.float32)
        return {
            "image": torch.from_numpy(image),
            "l_endpoints_norm": torch.from_numpy(data["l_endpoints_norm"].astype(np.float32)),
            "l_mask": torch.tensor(float(_npz_scalar(data["l_mask"])), dtype=torch.float32),
            "p_normal_lps": torch.from_numpy(data["p_normal_lps"].astype(np.float32)),
            "p_offset_mm": torch.tensor(float(_npz_scalar(data["p_offset_mm"])), dtype=torch.float32),
            "p_mask": torch.tensor(float(_npz_scalar(data["p_mask"])), dtype=torch.float32),
            "case_id": str(row["case_id"]),
            "tooth_fdi": int(row["tooth_fdi"]),
        }


class DFDataset(Dataset):
    """
    Three-plane MPR dataset. Each .npz includes:
      image: [3,H,W]
      d_endpoints_xy: [2,2]
      f_endpoints_xy: [2,2]
      d_endpoint_mask, f_endpoint_mask
      d_positive, f_positive
      d_length_mm, f_length_mm
      pixel_spacing_xy_mm: [2]
    """

    def __init__(
        self,
        manifest_csv: str | Path,
        split: str,
        fold: int,
        heatmap_sigma_px: float = 2.0,
        augment: bool = False,
    ):
        df = pd.read_csv(manifest_csv)
        if "fold" in df.columns:
            df = df[df["fold"] != fold] if split == "train" else df[df["fold"] == fold]
        self.df = df.reset_index(drop=True)
        self.sigma = float(heatmap_sigma_px)
        self.augment = augment

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor | str | int]:
        row = self.df.iloc[index]
        data = np.load(row["sample_path"], allow_pickle=False)
        image = data["image"].astype(np.float32)
        d_xy = data["d_endpoints_xy"].astype(np.float32)
        f_xy = data["f_endpoints_xy"].astype(np.float32)
        d_mask = float(_npz_scalar(data["d_endpoint_mask"]))
        f_mask = float(_npz_scalar(data["f_endpoint_mask"]))
        _, h, w = image.shape
        heatmaps = np.zeros((4, h, w), dtype=np.float32)
        if d_mask:
            heatmaps[0] = gaussian_heatmap_2d((h, w), d_xy[0], self.sigma)
            heatmaps[1] = gaussian_heatmap_2d((h, w), d_xy[1], self.sigma)
        if f_mask:
            heatmaps[2] = gaussian_heatmap_2d((h, w), f_xy[0], self.sigma)
            heatmaps[3] = gaussian_heatmap_2d((h, w), f_xy[1], self.sigma)

        if self.augment:
            image = np.clip(
                image * np.random.uniform(0.9, 1.1) + np.random.uniform(-0.05, 0.05),
                0.0,
                1.0,
            )
            # P-plane normal has an inherent sign ambiguity. Reversing the
            # first/third MPR channels teaches invariance to n versus -n.
            if np.random.rand() < 0.5:
                image = image[[2, 1, 0]].copy()
            # A normal sign flip also mirrors the in-plane u axis. Horizontal
            # flip augmentation makes the endpoint model robust to this.
            if np.random.rand() < 0.5:
                image = image[:, :, ::-1].copy()
                heatmaps = heatmaps[:, :, ::-1].copy()
                d_xy[:, 0] = (w - 1) - d_xy[:, 0]
                f_xy[:, 0] = (w - 1) - f_xy[:, 0]

        return {
            "image": torch.from_numpy(image),
            "endpoint_heatmaps": torch.from_numpy(heatmaps),
            "d_endpoints_xy": torch.from_numpy(d_xy),
            "f_endpoints_xy": torch.from_numpy(f_xy),
            "d_endpoint_mask": torch.tensor(d_mask, dtype=torch.float32),
            "f_endpoint_mask": torch.tensor(f_mask, dtype=torch.float32),
            "d_positive": torch.tensor(float(_npz_scalar(data["d_positive"])), dtype=torch.float32),
            "f_positive": torch.tensor(float(_npz_scalar(data["f_positive"])), dtype=torch.float32),
            "d_length_mm": torch.tensor(float(_npz_scalar(data["d_length_mm"])), dtype=torch.float32),
            "f_length_mm": torch.tensor(float(_npz_scalar(data["f_length_mm"])), dtype=torch.float32),
            "pixel_spacing_xy_mm": torch.from_numpy(data["pixel_spacing_xy_mm"].astype(np.float32)),
            "case_id": str(row["case_id"]),
            "tooth_fdi": int(row["tooth_fdi"]),
        }
