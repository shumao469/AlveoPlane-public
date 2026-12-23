from __future__ import annotations

import contextlib
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, average_precision_score, f1_score, roc_auc_score
from torch.utils.data import Dataset


def scalar_from_npz(data: Any, key: str, default: float = 0.0) -> float:
    if key not in data:
        return float(default)
    value = np.asarray(data[key]).reshape(-1)
    return float(value[0]) if value.size else float(default)


def array_from_npz(data: Any, key: str, shape: tuple[int, ...], default: float = 0.0) -> np.ndarray:
    if key not in data:
        return np.full(shape, default, dtype=np.float32)
    value = np.asarray(data[key], dtype=np.float32)
    if value.shape != shape:
        value = value.reshape(shape)
    return value


def normalize_state(value: Any) -> tuple[int, int]:
    text = str(value).strip().upper().replace("-", "_").replace(" ", "_")
    mapping = {
        "N": (0, 0), "NORMAL": (0, 0), "NEGATIVE": (0, 0),
        "D": (1, 0), "D_ONLY": (1, 0), "DEHISCENCE": (1, 0),
        "F": (0, 1), "F_ONLY": (0, 1), "FENESTRATION": (0, 1),
        "DF": (1, 1), "FD": (1, 1), "D_AND_F": (1, 1), "BOTH": (1, 1),
    }
    if text not in mapping:
        raise ValueError(f"Unsupported diagnosis state: {value!r}")
    return mapping[text]


def infer_binary_labels(
    frame: pd.DataFrame,
    *,
    state_column: str = "",
    d_column: str = "",
    f_column: str = "",
) -> pd.DataFrame:
    result = frame.copy()
    if state_column:
        labels = result[state_column].map(normalize_state)
        result["D_true"] = [x[0] for x in labels]
        result["F_true"] = [x[1] for x in labels]
        return result

    d_candidates = [d_column, "D_true", "d_true", "D_positive", "d_positive", "is_D", "D"]
    f_candidates = [f_column, "F_true", "f_true", "F_positive", "f_positive", "is_F", "F"]
    d_name = next((x for x in d_candidates if x and x in result.columns), None)
    f_name = next((x for x in f_candidates if x and x in result.columns), None)
    if d_name is None or f_name is None:
        raise ValueError("Cannot infer D/F labels. Supply state or D/F columns.")
    result["D_true"] = pd.to_numeric(result[d_name], errors="raise").astype(int)
    result["F_true"] = pd.to_numeric(result[f_name], errors="raise").astype(int)
    return result


def inspect_npz_supervision(path: str | Path) -> dict[str, Any]:
    path = Path(path)
    with np.load(path, allow_pickle=False) as data:
        keys = set(data.files)
        return {
            "sample_path": str(path),
            "has_image": "image" in keys,
            "has_L": scalar_from_npz(data, "l_mask", 0.0) > 0.5,
            "has_P": scalar_from_npz(data, "p_mask", 0.0) > 0.5,
            "has_D_endpoint": scalar_from_npz(data, "d_endpoint_mask", 0.0) > 0.5,
            "has_F_endpoint": scalar_from_npz(data, "f_endpoint_mask", 0.0) > 0.5,
            "has_D_class": "d_positive" in keys or "D_true" in keys,
            "has_F_class": "f_positive" in keys or "F_true" in keys,
            "has_D_length": "d_length_mm" in keys,
            "has_F_length": "f_length_mm" in keys,
            "npz_keys": ";".join(sorted(keys)),
        }


class PartialSupervisionDataset(Dataset):
    def __init__(self, manifest_csv: str | Path, split: str, fold: int, *, augment: bool = False):
        frame = pd.read_csv(manifest_csv)
        frame["case_id"] = frame["case_id"].astype(str)
        frame["tooth_fdi"] = pd.to_numeric(frame["tooth_fdi"], errors="raise").astype(int)
        frame["fold"] = pd.to_numeric(frame["fold"], errors="raise").astype(int)
        frame = frame[frame["fold"] != fold] if split == "train" else frame[frame["fold"] == fold]
        if frame.empty:
            raise ValueError(f"No rows for split={split}, fold={fold}")
        self.frame = frame.reset_index(drop=True)
        self.augment = augment

    def __len__(self) -> int:
        return len(self.frame)

    def __getitem__(self, index: int) -> dict[str, Any]:
        row = self.frame.iloc[index]
        path = Path(str(row["sample_path"]))
        with np.load(path, allow_pickle=False) as data:
            image = np.asarray(data["image"], dtype=np.float32)
            if self.augment:
                image = np.clip(
                    image * np.random.uniform(0.92, 1.08) + np.random.uniform(-0.04, 0.04),
                    0.0, 1.0,
                )
            sample = {
                "image": torch.from_numpy(image),
                "roi_half_extent_mm_xyz": torch.from_numpy(
                    array_from_npz(data, "roi_half_extent_mm_xyz", (3,), 12.0)
                ),
                "l_endpoints_norm": torch.from_numpy(
                    array_from_npz(data, "l_endpoints_norm", (2, 3))
                ),
                "l_mask": torch.tensor(scalar_from_npz(data, "l_mask", 0.0), dtype=torch.float32),
                "p_normal_lps": torch.from_numpy(
                    array_from_npz(data, "p_normal_lps", (3,))
                ),
                "p_offset_mm": torch.tensor(
                    scalar_from_npz(data, "p_offset_mm", 0.0), dtype=torch.float32
                ),
                "p_mask": torch.tensor(scalar_from_npz(data, "p_mask", 0.0), dtype=torch.float32),
                "d_endpoints_norm": torch.from_numpy(
                    array_from_npz(data, "d_endpoints_norm", (2, 3))
                ),
                "f_endpoints_norm": torch.from_numpy(
                    array_from_npz(data, "f_endpoints_norm", (2, 3))
                ),
                "d_endpoint_mask": torch.tensor(
                    scalar_from_npz(data, "d_endpoint_mask", 0.0), dtype=torch.float32
                ),
                "f_endpoint_mask": torch.tensor(
                    scalar_from_npz(data, "f_endpoint_mask", 0.0), dtype=torch.float32
                ),
                "d_length_mm": torch.tensor(
                    scalar_from_npz(data, "d_length_mm", 0.0), dtype=torch.float32
                ),
                "f_length_mm": torch.tensor(
                    scalar_from_npz(data, "f_length_mm", 0.0), dtype=torch.float32
                ),
                "pixel_spacing_xy_mm": torch.from_numpy(
                    array_from_npz(data, "pixel_spacing_xy_mm", (2,), 0.15)
                ),
                "roi_center_lps_mm": torch.from_numpy(
                    array_from_npz(data, "roi_center_lps_mm", (3,), 0.0)
                ),
            }

        coarse = str(row["supervision_type"]).lower() == "coarse"
        if coarse:
            for key in ["l_mask", "p_mask", "d_endpoint_mask", "f_endpoint_mask"]:
                sample[key] = torch.tensor(0.0, dtype=torch.float32)

        sample.update({
            "case_id": str(row["case_id"]),
            "tooth_fdi": int(row["tooth_fdi"]),
            "fold": int(row["fold"]),
            "sample_path": str(path),
            "supervision_type": str(row["supervision_type"]),
            "D_true": torch.tensor(float(row["D_true"]), dtype=torch.float32),
            "F_true": torch.tensor(float(row["F_true"]), dtype=torch.float32),
            "classification_mask": torch.tensor(
                float(row.get("classification_mask", 1.0)), dtype=torch.float32
            ),
        })
        sample["d_positive"] = sample["D_true"]
        sample["f_positive"] = sample["F_true"]
        return sample


def subset_batch(batch: dict[str, Any], selector: torch.Tensor) -> dict[str, Any]:
    selector = selector.bool()
    indices = selector.nonzero(as_tuple=False).flatten().tolist()
    batch_size = selector.numel()
    result = {}
    for key, value in batch.items():
        if torch.is_tensor(value) and value.shape[:1] == (batch_size,):
            result[key] = value[selector]
        elif isinstance(value, list) and len(value) == batch_size:
            result[key] = [value[i] for i in indices]
        else:
            result[key] = value
    return result


@contextlib.contextmanager
def frozen_parameters(module: torch.nn.Module):
    states = [p.requires_grad for p in module.parameters()]
    try:
        for p in module.parameters():
            p.requires_grad_(False)
        yield
    finally:
        for p, state in zip(module.parameters(), states):
            p.requires_grad_(state)


def masked_bce_with_logits(
    logits: torch.Tensor,
    targets: torch.Tensor,
    mask: torch.Tensor,
    *,
    pos_weight: torch.Tensor | None = None,
    focal_gamma: float = 0.0,
) -> torch.Tensor:
    loss = F.binary_cross_entropy_with_logits(
        logits.float(),
        targets.float(),
        reduction="none",
        pos_weight=None if pos_weight is None else pos_weight.to(logits.device).float(),
    )
    if focal_gamma > 0:
        probability = torch.sigmoid(logits.float())
        pt = probability * targets + (1.0 - probability) * (1.0 - targets)
        loss = (1.0 - pt).pow(float(focal_gamma)) * loss
    mask = mask.float()
    while mask.ndim < loss.ndim:
        mask = mask.unsqueeze(-1)
    return (loss * mask).sum() / mask.expand_as(loss).sum().clamp_min(1.0)


def compute_pos_weight(manifest_csv: str | Path, *, heldout_fold: int, max_weight: float = 8.0) -> torch.Tensor:
    frame = pd.read_csv(manifest_csv)
    train = frame[frame["fold"] != heldout_fold]
    labels = train[["D_true", "F_true"]].astype(float).to_numpy()
    positive = labels.sum(axis=0)
    negative = len(labels) - positive
    weight = np.clip(negative / np.clip(positive, 1.0, None), 1.0, max_weight)
    return torch.tensor(weight, dtype=torch.float32)


def binary_metrics(y_true: Iterable[int], probability: Iterable[float], threshold: float = 0.5) -> dict[str, float]:
    y = np.asarray(list(y_true), dtype=int)
    p = np.asarray(list(probability), dtype=float)
    pred = (p >= threshold).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum())
    tn = int(((pred == 0) & (y == 0)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    result = {
        "n": int(len(y)),
        "positive_n": int(y.sum()),
        "negative_n": int((1 - y).sum()),
        "accuracy": float(accuracy_score(y, pred)),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "tp": tp, "tn": tn, "fp": fp, "fn": fn,
        "sensitivity": tp / max(tp + fn, 1),
        "specificity": tn / max(tn + fp, 1),
        "ppv": tp / max(tp + fp, 1),
        "npv": tn / max(tn + fn, 1),
    }
    if np.unique(y).size == 2:
        result["auroc"] = float(roc_auc_score(y, p))
        result["auprc"] = float(average_precision_score(y, p))
    else:
        result["auroc"] = float("nan")
        result["auprc"] = float("nan")
    return result
