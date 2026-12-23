from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset


def _scalar(value) -> float:
    if isinstance(value, np.ndarray) and value.shape == ():
        value = value.item()
    return float(value)


class TeacherForcedJointDataset(Dataset):
    """Paired LP ROI and expert-plane DF MPR samples for Step 3."""

    def __init__(self, manifest_csv: str | Path, split: str, fold: int, augment: bool = False):
        df = pd.read_csv(manifest_csv)
        if "fold" in df.columns:
            df = df[df["fold"] != fold] if split == "train" else df[df["fold"] == fold]
        self.df = df.reset_index(drop=True)
        self.augment = bool(augment)

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, index: int) -> dict:
        row = self.df.iloc[index]
        lp = np.load(row["lp_sample_path"], allow_pickle=False)
        df = np.load(row["df_sample_path"], allow_pickle=False)
        roi = lp["image"].astype(np.float32)
        mpr = df["image"].astype(np.float32)
        endpoint_heatmaps = df["endpoint_heatmaps"].astype(np.float32) if "endpoint_heatmaps" in df.files else None

        # Existing prepared DF samples do not persist heatmaps; create them lazily
        # through the base DFDataset-style helper in advanced_losses if needed.
        if self.augment:
            scale = np.random.uniform(0.9, 1.1)
            shift = np.random.uniform(-0.05, 0.05)
            roi = np.clip(roi * scale + shift, 0.0, 1.0)
            mpr = np.clip(mpr * scale + shift, 0.0, 1.0)

        result = {
            "roi_image": torch.from_numpy(roi),
            "mpr_image": torch.from_numpy(mpr),
            "l_endpoints_norm": torch.from_numpy(lp["l_endpoints_norm"].astype(np.float32)),
            "l_mask": torch.tensor(_scalar(lp["l_mask"]), dtype=torch.float32),
            "p_normal_lps": torch.from_numpy(lp["p_normal_lps"].astype(np.float32)),
            "p_offset_mm": torch.tensor(_scalar(lp["p_offset_mm"]), dtype=torch.float32),
            "p_mask": torch.tensor(_scalar(lp["p_mask"]), dtype=torch.float32),
            "d_endpoints_xy": torch.from_numpy(df["d_endpoints_xy"].astype(np.float32)),
            "f_endpoints_xy": torch.from_numpy(df["f_endpoints_xy"].astype(np.float32)),
            "d_endpoint_mask": torch.tensor(_scalar(df["d_endpoint_mask"]), dtype=torch.float32),
            "f_endpoint_mask": torch.tensor(_scalar(df["f_endpoint_mask"]), dtype=torch.float32),
            "d_positive": torch.tensor(_scalar(df["d_positive"]), dtype=torch.float32),
            "f_positive": torch.tensor(_scalar(df["f_positive"]), dtype=torch.float32),
            "d_length_mm": torch.tensor(_scalar(df["d_length_mm"]), dtype=torch.float32),
            "f_length_mm": torch.tensor(_scalar(df["f_length_mm"]), dtype=torch.float32),
            "pixel_spacing_xy_mm": torch.from_numpy(df["pixel_spacing_xy_mm"].astype(np.float32)),
            "case_id": str(row["case_id"]),
            "tooth_fdi": int(row["tooth_fdi"]),
        }
        if endpoint_heatmaps is not None:
            result["endpoint_heatmaps"] = torch.from_numpy(endpoint_heatmaps)
        return result


class E2EToothDataset(Dataset):
    """3D ROI plus LP and D/F physical targets for differentiable-MPR training."""

    def __init__(self, manifest_csv: str | Path, split: str, fold: int, augment: bool = False):
        df = pd.read_csv(manifest_csv)
        if "fold" in df.columns:
            df = df[df["fold"] != fold] if split == "train" else df[df["fold"] == fold]
        self.df = df.reset_index(drop=True)
        self.augment = bool(augment)

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, index: int) -> dict:
        row = self.df.iloc[index]
        data = np.load(row["sample_path"], allow_pickle=False)
        image = data["image"].astype(np.float32)
        if self.augment:
            image = np.clip(
                image * np.random.uniform(0.9, 1.1) + np.random.uniform(-0.05, 0.05),
                0.0,
                1.0,
            )
            if np.random.rand() < 0.25:
                image += np.random.normal(0.0, 0.01, image.shape).astype(np.float32)

        return {
            "image": torch.from_numpy(image),
            "l_endpoints_norm": torch.from_numpy(data["l_endpoints_norm"].astype(np.float32)),
            "l_mask": torch.tensor(_scalar(data["l_mask"]), dtype=torch.float32),
            "p_normal_lps": torch.from_numpy(data["p_normal_lps"].astype(np.float32)),
            "p_offset_mm": torch.tensor(_scalar(data["p_offset_mm"]), dtype=torch.float32),
            "p_mask": torch.tensor(_scalar(data["p_mask"]), dtype=torch.float32),
            "d_endpoints_norm": torch.from_numpy(data["d_endpoints_norm"].astype(np.float32)),
            "f_endpoints_norm": torch.from_numpy(data["f_endpoints_norm"].astype(np.float32)),
            "d_endpoint_mask": torch.tensor(_scalar(data["d_endpoint_mask"]), dtype=torch.float32),
            "f_endpoint_mask": torch.tensor(_scalar(data["f_endpoint_mask"]), dtype=torch.float32),
            "d_positive": torch.tensor(_scalar(data["d_positive"]), dtype=torch.float32),
            "f_positive": torch.tensor(_scalar(data["f_positive"]), dtype=torch.float32),
            "d_length_mm": torch.tensor(_scalar(data["d_length_mm"]), dtype=torch.float32),
            "f_length_mm": torch.tensor(_scalar(data["f_length_mm"]), dtype=torch.float32),
            "roi_half_extent_mm_xyz": torch.from_numpy(data["roi_half_extent_mm_xyz"].astype(np.float32)),
            "pixel_spacing_xy_mm": torch.from_numpy(data["pixel_spacing_xy_mm"].astype(np.float32)),
            "case_id": str(row["case_id"]),
            "tooth_fdi": int(row["tooth_fdi"]),
        }


class DetectorDatasetV2(Dataset):
    """Whole-CBCT detector dataset including physical spacing for mm losses."""

    def __init__(self, manifest_csv: str | Path, split: str, fold: int, sigma_vox: float = 2.0, augment: bool = False):
        from .geometry import gaussian_heatmap_3d
        from .constants import ANTERIOR_FDI

        self.gaussian_heatmap_3d = gaussian_heatmap_3d
        self.num_teeth = len(ANTERIOR_FDI)
        df = pd.read_csv(manifest_csv)
        if "fold" in df.columns:
            df = df[df["fold"] != fold] if split == "train" else df[df["fold"] == fold]
        self.df = df.reset_index(drop=True)
        self.sigma = float(sigma_vox)
        self.augment = bool(augment)

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, index: int) -> dict:
        row = self.df.iloc[index]
        data = np.load(row["sample_path"], allow_pickle=False)
        image = data["image"].astype(np.float32)
        centers = data["centers_xyz"].astype(np.float32)
        mask = data["center_mask"].astype(np.float32)
        spacing = data["spacing_xyz_mm"].astype(np.float32)
        _, d, h, w = image.shape
        heatmaps = np.zeros((self.num_teeth, d, h, w), np.float32)
        for channel in range(self.num_teeth):
            if mask[channel] > 0:
                heatmaps[channel] = self.gaussian_heatmap_3d((d, h, w), centers[channel], self.sigma)
        if self.augment:
            image = np.clip(
                image * np.random.uniform(0.9, 1.1) + np.random.uniform(-0.05, 0.05),
                0.0,
                1.0,
            )
            if np.random.rand() < 0.3:
                image += np.random.normal(0.0, 0.015, image.shape).astype(np.float32)
        return {
            "image": torch.from_numpy(image),
            "heatmap": torch.from_numpy(heatmaps),
            "center_mask": torch.from_numpy(mask),
            "centers_xyz": torch.from_numpy(centers),
            "spacing_xyz_mm": torch.from_numpy(spacing),
            "case_id": str(row["case_id"]),
        }


class RootBoneSupportDataset(Dataset):
    """Prepared Step-5 samples with dense segmentation and support-field targets."""

    def __init__(self, manifest_csv: str | Path, split: str, fold: int, augment: bool = False):
        df = pd.read_csv(manifest_csv)
        if "fold" in df.columns:
            df = df[df["fold"] != fold] if split == "train" else df[df["fold"] == fold]
        self.df = df.reset_index(drop=True)
        self.augment = bool(augment)

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, index: int) -> dict:
        row = self.df.iloc[index]
        data = np.load(row["sample_path"], allow_pickle=False)
        image = data["image"].astype(np.float32)
        if self.augment:
            image = np.clip(
                image * np.random.uniform(0.9, 1.1) + np.random.uniform(-0.05, 0.05),
                0.0,
                1.0,
            )
        return {
            "image": torch.from_numpy(image),
            "root_mask": torch.from_numpy(data["root_mask"].astype(np.float32)),
            "bone_mask": torch.from_numpy(data["bone_mask"].astype(np.float32)),
            "root_surface_mask": torch.from_numpy(data["root_surface_mask"].astype(np.float32)),
            "support_presence": torch.from_numpy(data["support_presence"].astype(np.float32)),
            "support_distance_mm": torch.from_numpy(data["support_distance_mm"].astype(np.float32)),
            "support_thickness_mm": torch.from_numpy(data["support_thickness_mm"].astype(np.float32)),
            "spacing_xyz_mm": torch.from_numpy(data["spacing_xyz_mm"].astype(np.float32)),
            "case_id": str(row["case_id"]),
            "tooth_fdi": int(row["tooth_fdi"]),
        }
