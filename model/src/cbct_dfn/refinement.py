from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    roc_auc_score,
    roc_curve,
)
from torch.utils.data import Dataset

from cbct_dfn.advanced_losses import e2e_joint_loss
from cbct_dfn.geometry import endpoint_length_mm, normalize_torch, soft_argmax_2d
from cbct_dfn.poststep4 import diagnostic_state


EPS = 1e-8
TOOTH_KEYS = ["fold", "mode", "case_id", "tooth_fdi"]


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


def _first_consistent(group: pd.DataFrame, column: str) -> Any:
    if column not in group:
        return np.nan
    values = group[column].dropna()
    if values.empty:
        return np.nan
    unique = pd.unique(values)
    if len(unique) > 1:
        raise ValueError(
            f"Inconsistent {column} within tooth group "
            f"{group[TOOTH_KEYS].iloc[0].to_dict()}: {unique[:10]}"
        )
    return unique[0]


def _numeric(group: pd.DataFrame, column: str) -> np.ndarray:
    if column not in group:
        return np.asarray([], dtype=float)
    return pd.to_numeric(group[column], errors="coerce").dropna().to_numpy(float)


def _mean(group: pd.DataFrame, column: str) -> float:
    values = _numeric(group, column)
    return float(values.mean()) if values.size else float("nan")


def _median(group: pd.DataFrame, column: str) -> float:
    values = _numeric(group, column)
    return float(np.median(values)) if values.size else float("nan")


def _std(group: pd.DataFrame, column: str) -> float:
    values = _numeric(group, column)
    return float(np.std(values, ddof=0)) if values.size else float("nan")


def aggregate_jitter_predictions(
    predictions: pd.DataFrame,
    *,
    d_threshold_mm: float = 2.0,
    f_threshold: float = 0.5,
    length_aggregation: str = "median",
) -> pd.DataFrame:
    """
    Collapse repeated jitter copies to one row per fold/mode/patient/tooth.

    Probabilities and plane errors are averaged. Geometric endpoint coordinates
    and lengths use a median by default because one perturbed crop can generate
    an unstable soft-argmax. True labels must be identical across copies.
    """
    required = set(TOOTH_KEYS) | {
        "D_true",
        "F_true",
        "D_pred_length_mm",
        "F_pred_length_mm",
        "F_probability",
    }
    missing = required - set(predictions.columns)
    if missing:
        raise ValueError(f"Missing columns for jitter aggregation: {sorted(missing)}")

    if length_aggregation not in {"mean", "median"}:
        raise ValueError("length_aggregation must be mean or median")
    length_fn = _median if length_aggregation == "median" else _mean

    rows: list[dict[str, Any]] = []
    endpoint_columns = [
        c
        for c in predictions.columns
        if c.endswith("_x_px") or c.endswith("_y_px")
    ]

    for key, group in predictions.groupby(TOOTH_KEYS, sort=True, dropna=False):
        row = dict(zip(TOOTH_KEYS, key))
        row.update(
            {
                "copy_count": int(len(group)),
                "copy_indices": ",".join(
                    str(int(v))
                    for v in sorted(
                        pd.to_numeric(
                            group.get("copy_index", pd.Series([0] * len(group))),
                            errors="coerce",
                        )
                        .fillna(0)
                        .astype(int)
                        .unique()
                    )
                ),
                "D_true": int(_first_consistent(group, "D_true")),
                "F_true": int(_first_consistent(group, "F_true")),
                "D_true_length_mm": float(
                    _first_consistent(group, "D_true_length_mm")
                ),
                "F_true_length_mm": float(
                    _first_consistent(group, "F_true_length_mm")
                ),
                "D_aux_probability": _mean(group, "D_aux_probability"),
                "F_probability": _mean(group, "F_probability"),
                "D_pred_length_mm": length_fn(group, "D_pred_length_mm"),
                "F_pred_length_mm": length_fn(group, "F_pred_length_mm"),
                "D_pred_length_mm_jitter_std": _std(
                    group, "D_pred_length_mm"
                ),
                "F_pred_length_mm_jitter_std": _std(
                    group, "F_pred_length_mm"
                ),
                "D_aux_probability_jitter_std": _std(
                    group, "D_aux_probability"
                ),
                "F_probability_jitter_std": _std(
                    group, "F_probability"
                ),
                "P_normal_error_deg": _mean(group, "P_normal_error_deg"),
                "P_normal_error_deg_max": (
                    float(np.max(_numeric(group, "P_normal_error_deg")))
                    if _numeric(group, "P_normal_error_deg").size
                    else float("nan")
                ),
                "P_normal_error_deg_jitter_std": _std(
                    group, "P_normal_error_deg"
                ),
                "P_offset_error_mm": _mean(group, "P_offset_error_mm"),
                "P_offset_error_mm_max": (
                    float(np.max(_numeric(group, "P_offset_error_mm")))
                    if _numeric(group, "P_offset_error_mm").size
                    else float("nan")
                ),
            }
        )
        if "sample_path" in group:
            row["sample_paths"] = ";".join(
                sorted(group["sample_path"].astype(str).unique())
            )
        if "sample_index" in group:
            row["sample_indices"] = ",".join(
                str(int(v))
                for v in sorted(
                    pd.to_numeric(group["sample_index"], errors="coerce")
                    .dropna()
                    .astype(int)
                    .unique()
                )
            )
        for column in endpoint_columns:
            row[column] = length_fn(group, column)

        row["D_pred"] = int(row["D_pred_length_mm"] > d_threshold_mm)
        row["F_pred"] = int(row["F_probability"] >= f_threshold)
        row["diagnosis_true"] = diagnostic_state(row["D_true"], row["F_true"])
        row["diagnosis_pred"] = diagnostic_state(row["D_pred"], row["F_pred"])
        rows.append(row)

    result = pd.DataFrame(rows)
    duplicated = result.duplicated(TOOTH_KEYS, keep=False)
    if duplicated.any():
        raise AssertionError(
            f"Aggregation still has duplicate tooth rows: "
            f"{result.loc[duplicated, TOOTH_KEYS].head(20).to_dict('records')}"
        )
    return result


def verify_locked_oof(
    frame: pd.DataFrame,
    *,
    expected_modes: Sequence[str] = ("oracle_P", "automatic_P"),
) -> dict[str, Any]:
    required = set(TOOTH_KEYS) | {"D_true", "F_true"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"Locked OOF is missing columns: {sorted(missing)}")

    duplicated = frame.duplicated(TOOTH_KEYS, keep=False)
    if duplicated.any():
        raise ValueError(
            "Locked OOF contains duplicate fold/mode/case/tooth rows: "
            f"{frame.loc[duplicated, TOOTH_KEYS].head(20).to_dict('records')}"
        )

    patient_folds = frame.groupby("case_id")["fold"].nunique()
    leakage = patient_folds[patient_folds > 1]
    if len(leakage):
        raise ValueError(
            f"Patient leakage across validation folds: {leakage.to_dict()}"
        )

    modes = set(frame["mode"].astype(str).unique())
    missing_modes = set(expected_modes) - modes
    if missing_modes:
        raise ValueError(f"Missing expected modes: {sorted(missing_modes)}")

    pair_counts = (
        frame.groupby(["fold", "case_id", "tooth_fdi"])["mode"]
        .nunique()
        .reset_index(name="mode_count")
    )
    incomplete = pair_counts[
        pair_counts["mode_count"] != len(expected_modes)
    ]
    if len(incomplete):
        raise ValueError(
            "Some teeth do not have all paired modes: "
            f"{incomplete.head(20).to_dict('records')}"
        )

    per_mode = (
        frame.groupby("mode")
        .agg(
            rows=("tooth_fdi", "size"),
            patients=("case_id", "nunique"),
            teeth=("tooth_fdi", "size"),
        )
        .reset_index()
        .to_dict("records")
    )
    return {
        "rows": int(len(frame)),
        "patients": int(frame["case_id"].nunique()),
        "folds": sorted(int(v) for v in frame["fold"].unique()),
        "per_mode": per_mode,
    }


def feature_matrix_for_d(frame: pd.DataFrame) -> tuple[np.ndarray, list[str]]:
    """
    Deployable D features only: D class head, physical endpoint length and their
    interaction. Ground-truth plane error is deliberately excluded.
    """
    probability = pd.to_numeric(
        frame["D_aux_probability"], errors="coerce"
    ).fillna(0.5).clip(1e-5, 1 - 1e-5)
    logit = np.log(probability / (1.0 - probability))
    centered_length = (
        pd.to_numeric(frame["D_pred_length_mm"], errors="coerce")
        .fillna(0.0)
        .to_numpy(float)
        - 2.0
    )
    x = np.column_stack(
        [
            logit.to_numpy(float),
            centered_length,
            logit.to_numpy(float) * centered_length,
        ]
    )
    return x, ["D_aux_logit", "D_length_minus_2mm", "interaction"]


def choose_binary_threshold(
    y_true: Iterable[int],
    probability: Iterable[float],
    *,
    objective: str = "youden",
    target_sensitivity: float = 0.80,
) -> float:
    y = np.asarray(list(y_true), dtype=int)
    p = np.asarray(list(probability), dtype=float)
    valid = np.isfinite(y) & np.isfinite(p)
    y, p = y[valid], p[valid]
    if np.unique(y).size < 2:
        return 0.5

    candidates = np.unique(
        np.concatenate(
            [
                np.linspace(0.01, 0.99, 199),
                p,
            ]
        )
    )
    best_threshold = 0.5
    best_score = -np.inf
    for threshold in candidates:
        pred = (p >= threshold).astype(int)
        tp = int(((pred == 1) & (y == 1)).sum())
        tn = int(((pred == 0) & (y == 0)).sum())
        fp = int(((pred == 1) & (y == 0)).sum())
        fn = int(((pred == 0) & (y == 1)).sum())
        sensitivity = tp / max(tp + fn, 1)
        specificity = tn / max(tn + fp, 1)
        if objective == "youden":
            score = sensitivity + specificity - 1.0
        elif objective == "f1":
            score = f1_score(y, pred, zero_division=0)
        elif objective == "target_sensitivity":
            score = (
                specificity
                if sensitivity >= target_sensitivity
                else sensitivity - target_sensitivity - 1.0
            )
        else:
            raise ValueError(
                "objective must be youden, f1 or target_sensitivity"
            )
        if score > best_score:
            best_score = score
            best_threshold = float(threshold)
    return best_threshold


def crossfit_d_calibration(
    locked_oof: pd.DataFrame,
    *,
    mode: str = "automatic_P",
    objective: str = "youden",
    target_sensitivity: float = 0.80,
    c_value: float = 1.0,
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    """
    Cross-fitted calibration: each validation fold is calibrated using the
    other folds only. This prevents selecting a D threshold on the same teeth
    used for reporting that fold.
    """
    data = locked_oof[locked_oof["mode"] == mode].copy()
    if data.empty:
        raise ValueError(f"No rows for mode={mode}")
    folds = sorted(int(v) for v in data["fold"].unique())
    outputs = []
    models = []
    for heldout in folds:
        train = data[data["fold"] != heldout].copy()
        test = data[data["fold"] == heldout].copy()
        x_train, feature_names = feature_matrix_for_d(train)
        x_test, _ = feature_matrix_for_d(test)
        y_train = train["D_true"].astype(int).to_numpy()
        if np.unique(y_train).size < 2:
            raise ValueError(
                f"Fold {heldout}: calibration training data has one class only."
            )

        model = LogisticRegression(
            C=float(c_value),
            class_weight="balanced",
            max_iter=2000,
            solver="lbfgs",
            random_state=20260721 + heldout,
        )
        model.fit(x_train, y_train)
        train_probability = model.predict_proba(x_train)[:, 1]
        threshold = choose_binary_threshold(
            y_train,
            train_probability,
            objective=objective,
            target_sensitivity=target_sensitivity,
        )
        test_probability = model.predict_proba(x_test)[:, 1]
        test["D_probability_calibrated"] = test_probability
        test["D_pred_calibrated"] = (
            test_probability >= threshold
        ).astype(int)
        test["D_threshold_crossfit"] = threshold
        test["diagnosis_pred_calibrated"] = [
            diagnostic_state(d, f)
            for d, f in zip(
                test["D_pred_calibrated"].astype(int),
                test["F_pred"].astype(int),
            )
        ]
        outputs.append(test)
        models.append(
            {
                "heldout_fold": heldout,
                "feature_names": feature_names,
                "coefficient": model.coef_[0].tolist(),
                "intercept": float(model.intercept_[0]),
                "threshold": float(threshold),
                "objective": objective,
                "target_sensitivity": float(target_sensitivity),
                "training_rows": int(len(train)),
                "training_patients": int(train["case_id"].nunique()),
            }
        )
    return pd.concat(outputs, ignore_index=True), models


def binary_metric_summary(
    y_true: Iterable[int],
    probability: Iterable[float],
    prediction: Iterable[int],
) -> dict[str, float]:
    y = np.asarray(list(y_true), dtype=int)
    p = np.asarray(list(probability), dtype=float)
    pred = np.asarray(list(prediction), dtype=int)
    valid = np.isfinite(y) & np.isfinite(p) & np.isfinite(pred)
    y, p, pred = y[valid], p[valid], pred[valid]
    result = {
        "n": int(len(y)),
        "accuracy": float(accuracy_score(y, pred)) if len(y) else np.nan,
        "f1": float(f1_score(y, pred, zero_division=0)) if len(y) else np.nan,
    }
    if np.unique(y).size == 2:
        result["auroc"] = float(roc_auc_score(y, p))
        result["auprc"] = float(average_precision_score(y, p))
    else:
        result["auroc"] = np.nan
        result["auprc"] = np.nan
    tp = int(((pred == 1) & (y == 1)).sum())
    tn = int(((pred == 0) & (y == 0)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    result.update(
        {
            "tp": tp,
            "tn": tn,
            "fp": fp,
            "fn": fn,
            "sensitivity": tp / max(tp + fn, 1),
            "specificity": tn / max(tn + fp, 1),
            "ppv": tp / max(tp + fp, 1),
            "npv": tn / max(tn + fn, 1),
        }
    )
    return result


def build_hardcase_weights(
    locked_oof: pd.DataFrame,
    *,
    anchor_pairs: pd.DataFrame | None = None,
    mode: str = "automatic_P",
    max_weight: float = 8.0,
) -> pd.DataFrame:
    data = locked_oof[locked_oof["mode"] == mode].copy()
    if data.empty:
        raise ValueError(f"No rows for mode={mode}")
    rows = []
    anchor_map: dict[tuple[str, int], pd.Series] = {}
    if anchor_pairs is not None and len(anchor_pairs):
        for _, row in anchor_pairs.iterrows():
            anchor_map[(str(row["case_id"]), int(row["tooth_fdi"]))] = row

    for _, row in data.iterrows():
        reasons: list[str] = []
        weight = 1.0
        if int(row["D_pred"]) != int(row["D_true"]):
            weight += 1.25
            reasons.append("D_error")
        if int(row["F_pred"]) != int(row["F_true"]):
            weight += 1.25
            reasons.append("F_error")
        if str(row["diagnosis_pred"]) != str(row["diagnosis_true"]):
            weight += 1.0
            reasons.append("diagnosis_error")

        p_angle = float(row.get("P_normal_error_deg", np.nan))
        if np.isfinite(p_angle):
            weight += min(max(p_angle - 8.0, 0.0) / 12.0, 2.0)
            if p_angle >= 15.0:
                reasons.append("P_angle_outlier")

        p_jitter = float(row.get("P_normal_error_deg_jitter_std", np.nan))
        if np.isfinite(p_jitter) and p_jitter > 2.5:
            weight += min(p_jitter / 5.0, 1.0)
            reasons.append("P_jitter_unstable")

        d_length = float(row.get("D_pred_length_mm", np.nan))
        if np.isfinite(d_length) and abs(d_length - 2.0) <= 0.4:
            weight += 0.5
            reasons.append("D_near_2mm")

        f_prob = float(row.get("F_probability", np.nan))
        if np.isfinite(f_prob) and abs(f_prob - 0.5) <= 0.12:
            weight += 0.5
            reasons.append("F_near_threshold")

        d_std = float(row.get("D_pred_length_mm_jitter_std", np.nan))
        f_std = float(row.get("F_probability_jitter_std", np.nan))
        if np.isfinite(d_std) and d_std > 0.5:
            weight += min(d_std, 1.0)
            reasons.append("D_jitter_unstable")
        if np.isfinite(f_std) and f_std > 0.12:
            weight += min(f_std * 3.0, 1.0)
            reasons.append("F_jitter_unstable")

        anchor = anchor_map.get((str(row["case_id"]), int(row["tooth_fdi"])))
        if anchor is not None:
            if bool(anchor.get("diagnosis_flip_due_anchor", False)):
                weight += 1.25
                reasons.append("anchor_diagnosis_flip")
            delta_angle = float(anchor.get("P_angle_increase_due_anchor_deg", np.nan))
            if np.isfinite(delta_angle) and delta_angle > 5.0:
                weight += min(delta_angle / 10.0, 1.0)
                reasons.append("anchor_P_degradation")

        if int(row["D_true"]) == 1:
            weight += 0.25
        if int(row["F_true"]) == 1:
            weight += 0.25

        rows.append(
            {
                "fold": int(row["fold"]),
                "case_id": str(row["case_id"]),
                "tooth_fdi": int(row["tooth_fdi"]),
                "sample_weight": float(min(weight, max_weight)),
                "hardcase_reasons": ";".join(reasons),
                "D_true": int(row["D_true"]),
                "F_true": int(row["F_true"]),
                "P_normal_error_deg": p_angle,
            }
        )
    return pd.DataFrame(rows)


def _scalar(array: np.ndarray | torch.Tensor | float) -> float:
    if isinstance(array, torch.Tensor):
        return float(array.detach().cpu().reshape(-1)[0])
    return float(np.asarray(array).reshape(-1)[0])


def _load_e2e_sample(
    sample_path: str | Path,
    *,
    augment: bool,
) -> dict[str, torch.Tensor]:
    data = np.load(sample_path, allow_pickle=False)
    image = data["image"].astype(np.float32)
    if augment:
        image = np.clip(
            image * np.random.uniform(0.90, 1.10)
            + np.random.uniform(-0.05, 0.05),
            0.0,
            1.0,
        )
        if np.random.rand() < 0.30:
            image = np.clip(
                image
                + np.random.normal(0.0, 0.012, image.shape).astype(np.float32),
                0.0,
                1.0,
            )
    return {
        "image": torch.from_numpy(image),
        "l_endpoints_norm": torch.from_numpy(
            data["l_endpoints_norm"].astype(np.float32)
        ),
        "l_mask": torch.tensor(_scalar(data["l_mask"]), dtype=torch.float32),
        "p_normal_lps": torch.from_numpy(
            data["p_normal_lps"].astype(np.float32)
        ),
        "p_offset_mm": torch.tensor(
            _scalar(data["p_offset_mm"]), dtype=torch.float32
        ),
        "p_mask": torch.tensor(_scalar(data["p_mask"]), dtype=torch.float32),
        "d_endpoints_norm": torch.from_numpy(
            data["d_endpoints_norm"].astype(np.float32)
        ),
        "f_endpoints_norm": torch.from_numpy(
            data["f_endpoints_norm"].astype(np.float32)
        ),
        "d_endpoint_mask": torch.tensor(
            _scalar(data["d_endpoint_mask"]), dtype=torch.float32
        ),
        "f_endpoint_mask": torch.tensor(
            _scalar(data["f_endpoint_mask"]), dtype=torch.float32
        ),
        "d_positive": torch.tensor(
            _scalar(data["d_positive"]), dtype=torch.float32
        ),
        "f_positive": torch.tensor(
            _scalar(data["f_positive"]), dtype=torch.float32
        ),
        "d_length_mm": torch.tensor(
            _scalar(data["d_length_mm"]), dtype=torch.float32
        ),
        "f_length_mm": torch.tensor(
            _scalar(data["f_length_mm"]), dtype=torch.float32
        ),
        "roi_half_extent_mm_xyz": torch.from_numpy(
            data["roi_half_extent_mm_xyz"].astype(np.float32)
        ),
        "pixel_spacing_xy_mm": torch.from_numpy(
            data["pixel_spacing_xy_mm"].astype(np.float32)
        ),
        "roi_center_lps_mm": torch.from_numpy(
            data["roi_center_lps_mm"].astype(np.float32)
        ),
    }


class PairedE2EToothDataset(Dataset):
    """
    One item is one patient/tooth with two independently jittered ROI copies.

    The pair enables invariance losses in global plane coordinates. Validation
    remains patient-fold separated.
    """

    def __init__(
        self,
        manifest_csv: str | Path,
        split: str,
        fold: int,
        *,
        hardcase_csv: str | Path | None = None,
        augment: bool = False,
    ):
        frame = pd.read_csv(manifest_csv)
        frame["case_id"] = frame["case_id"].astype(str)
        frame["tooth_fdi"] = pd.to_numeric(
            frame["tooth_fdi"], errors="raise"
        ).astype(int)
        if "fold" in frame:
            frame = (
                frame[frame["fold"] != fold]
                if split == "train"
                else frame[frame["fold"] == fold]
            )
        hardcase = None
        if hardcase_csv:
            hardcase = pd.read_csv(hardcase_csv)
            hardcase["case_id"] = hardcase["case_id"].astype(str)
            hardcase["tooth_fdi"] = pd.to_numeric(
                hardcase["tooth_fdi"], errors="raise"
            ).astype(int)
            hardcase = hardcase[
                ["case_id", "tooth_fdi", "sample_weight"]
            ].drop_duplicates(["case_id", "tooth_fdi"])
            frame = frame.merge(
                hardcase,
                on=["case_id", "tooth_fdi"],
                how="left",
            )
        if "sample_weight" not in frame:
            frame["sample_weight"] = 1.0
        frame["sample_weight"] = pd.to_numeric(
            frame["sample_weight"], errors="coerce"
        ).fillna(1.0)

        self.groups = [
            group.sort_values("copy_index" if "copy_index" in group else "sample_path")
            .reset_index(drop=True)
            for _, group in frame.groupby(["case_id", "tooth_fdi"], sort=True)
        ]
        self.augment = bool(augment)
        self.random_pair = split == "train"

    def __len__(self) -> int:
        return len(self.groups)

    @property
    def weights(self) -> np.ndarray:
        return np.asarray(
            [float(group["sample_weight"].max()) for group in self.groups],
            dtype=np.float64,
        )

    def __getitem__(self, index: int) -> dict[str, Any]:
        group = self.groups[index]
        if len(group) == 1:
            indices = [0, 0]
        elif self.random_pair:
            indices = np.random.choice(len(group), size=2, replace=False).tolist()
        else:
            indices = [0, 1]
        result: dict[str, Any] = {
            "case_id": str(group.iloc[0]["case_id"]),
            "tooth_fdi": int(group.iloc[0]["tooth_fdi"]),
            "sample_weight": torch.tensor(
                float(group["sample_weight"].max()), dtype=torch.float32
            ),
        }
        for prefix, row_index in zip(("a", "b"), indices):
            sample = _load_e2e_sample(
                group.iloc[row_index]["sample_path"],
                augment=self.augment,
            )
            for key, value in sample.items():
                result[f"{prefix}_{key}"] = value
        return result


def unprefix_batch(batch: dict[str, Any], prefix: str) -> dict[str, Any]:
    marker = prefix + "_"
    return {
        key[len(marker) :]: value
        for key, value in batch.items()
        if key.startswith(marker)
    }


def weighted_mean(values: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    values = values.float()
    weights = weights.float()
    while weights.ndim < values.ndim:
        weights = weights.unsqueeze(-1)
    return (values * weights).sum() / weights.expand_as(values).sum().clamp_min(1.0)


def focal_bce_with_logits(
    logits: torch.Tensor,
    target: torch.Tensor,
    *,
    pos_weight: torch.Tensor,
    sample_weight: torch.Tensor,
    gamma: float = 2.0,
) -> torch.Tensor:
    logits = logits.float()
    target = target.float()
    pos_weight = pos_weight.float().to(logits.device)
    bce = F.binary_cross_entropy_with_logits(
        logits,
        target,
        reduction="none",
        pos_weight=pos_weight,
    )
    probability = torch.sigmoid(logits)
    pt = probability * target + (1.0 - probability) * (1.0 - target)
    focal = (1.0 - pt).pow(float(gamma)) * bce
    per_sample = focal.mean(dim=1)
    return weighted_mean(per_sample, sample_weight)


def plane_angle_to_target(
    predicted: torch.Tensor,
    target: torch.Tensor,
) -> torch.Tensor:
    predicted = normalize_torch(predicted.float())
    target = normalize_torch(target.float())
    cosine = torch.abs((predicted * target).sum(-1)).clamp(0.0, 1.0 - 1e-7)
    return torch.acos(cosine)


def paired_plane_consistency(
    output_a: dict[str, Any],
    output_b: dict[str, Any],
    batch_a: dict[str, torch.Tensor],
    batch_b: dict[str, torch.Tensor],
    sample_weight: torch.Tensor,
) -> dict[str, torch.Tensor]:
    n_a = normalize_torch(output_a["lp"]["p_normal_lps"].float())
    n_b = normalize_torch(output_b["lp"]["p_normal_lps"].float())
    dot = (n_a * n_b).sum(-1)
    sign = torch.where(dot < 0, -torch.ones_like(dot), torch.ones_like(dot))
    n_b_aligned = n_b * sign[:, None]
    o_a = output_a["lp"]["p_offset_mm"].float()
    o_b = output_b["lp"]["p_offset_mm"].float() * sign
    center_a = batch_a["roi_center_lps_mm"].float()
    center_b = batch_b["roi_center_lps_mm"].float()
    q_a = o_a + (n_a * center_a).sum(-1)
    q_b = o_b + (n_b_aligned * center_b).sum(-1)

    normal = weighted_mean(1.0 - torch.abs(dot), sample_weight)
    global_offset = weighted_mean(
        F.smooth_l1_loss(q_a, q_b, reduction="none", beta=0.5),
        sample_weight,
    )

    prob_a = torch.sigmoid(output_a["df"]["class_logits"].float())
    prob_b = torch.sigmoid(output_b["df"]["class_logits"].float())
    probability = weighted_mean(
        (prob_a - prob_b).square().mean(-1),
        sample_weight,
    )

    coords_a = soft_argmax_2d(output_a["df"]["endpoint_logits"].float())
    coords_b = soft_argmax_2d(output_b["df"]["endpoint_logits"].float())
    spacing_a = batch_a["pixel_spacing_xy_mm"].float()
    spacing_b = batch_b["pixel_spacing_xy_mm"].float()
    lengths_a = torch.stack(
        [
            endpoint_length_mm(coords_a[:, 0:2], spacing_a),
            endpoint_length_mm(coords_a[:, 2:4], spacing_a),
        ],
        dim=1,
    )
    lengths_b = torch.stack(
        [
            endpoint_length_mm(coords_b[:, 0:2], spacing_b),
            endpoint_length_mm(coords_b[:, 2:4], spacing_b),
        ],
        dim=1,
    )
    length = weighted_mean(
        torch.abs(lengths_a - lengths_b).mean(-1),
        sample_weight,
    )
    return {
        "pair_normal": normal,
        "pair_global_offset_mm": global_offset,
        "pair_probability": probability,
        "pair_length_mm": length,
    }


def refined_pair_loss(
    output_a: dict[str, Any],
    output_b: dict[str, Any],
    batch_a: dict[str, torch.Tensor],
    batch_b: dict[str, torch.Tensor],
    *,
    sample_weight: torch.Tensor,
    pos_weight: torch.Tensor,
    output_hw: tuple[int, int],
    pixel_spacing_xy_mm: tuple[float, float],
    sigma_px: float,
    lp_weight: float,
    df_weight: float,
    plane_endpoint_weight: float,
    focal_gamma: float,
    focal_weight: float,
    p_angle_weight: float,
    pair_normal_weight: float,
    pair_offset_weight: float,
    pair_probability_weight: float,
    pair_length_weight: float,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    base_a, parts_a = e2e_joint_loss(
        output_a,
        batch_a,
        output_hw=output_hw,
        pixel_spacing_xy_mm=pixel_spacing_xy_mm,
        sigma_px=sigma_px,
        lp_weight=lp_weight,
        df_weight=df_weight,
        plane_endpoint_weight=plane_endpoint_weight,
    )
    base_b, parts_b = e2e_joint_loss(
        output_b,
        batch_b,
        output_hw=output_hw,
        pixel_spacing_xy_mm=pixel_spacing_xy_mm,
        sigma_px=sigma_px,
        lp_weight=lp_weight,
        df_weight=df_weight,
        plane_endpoint_weight=plane_endpoint_weight,
    )
    base = 0.5 * (base_a + base_b)

    target_a = torch.stack(
        [batch_a["d_positive"], batch_a["f_positive"]],
        dim=1,
    )
    target_b = torch.stack(
        [batch_b["d_positive"], batch_b["f_positive"]],
        dim=1,
    )
    focal = 0.5 * (
        focal_bce_with_logits(
            output_a["df"]["class_logits"],
            target_a,
            pos_weight=pos_weight,
            sample_weight=sample_weight,
            gamma=focal_gamma,
        )
        + focal_bce_with_logits(
            output_b["df"]["class_logits"],
            target_b,
            pos_weight=pos_weight,
            sample_weight=sample_weight,
            gamma=focal_gamma,
        )
    )

    angle_a = plane_angle_to_target(
        output_a["lp"]["p_normal_lps"],
        batch_a["p_normal_lps"],
    )
    angle_b = plane_angle_to_target(
        output_b["lp"]["p_normal_lps"],
        batch_b["p_normal_lps"],
    )
    angle = 0.5 * (
        weighted_mean(
            F.smooth_l1_loss(
                angle_a,
                torch.zeros_like(angle_a),
                reduction="none",
                beta=math.radians(5.0),
            ),
            sample_weight,
        )
        + weighted_mean(
            F.smooth_l1_loss(
                angle_b,
                torch.zeros_like(angle_b),
                reduction="none",
                beta=math.radians(5.0),
            ),
            sample_weight,
        )
    )

    pair = paired_plane_consistency(
        output_a, output_b, batch_a, batch_b, sample_weight
    )
    total = (
        base
        + focal_weight * focal
        + p_angle_weight * angle
        + pair_normal_weight * pair["pair_normal"]
        + pair_offset_weight * pair["pair_global_offset_mm"]
        + pair_probability_weight * pair["pair_probability"]
        + pair_length_weight * pair["pair_length_mm"]
    )
    return total, {
        "base": base.detach(),
        "focal_class": focal.detach(),
        "p_angle_rad": angle.detach(),
        **{key: value.detach() for key, value in pair.items()},
        "a_df_total": parts_a["df_total"],
        "b_df_total": parts_b["df_total"],
    }


def compute_class_pos_weight(
    manifest_csv: str | Path,
    *,
    fold: int,
    max_weight: float = 8.0,
) -> torch.Tensor:
    frame = pd.read_csv(manifest_csv)
    if "fold" in frame:
        frame = frame[frame["fold"] != fold]
    labels = []
    for _, group in frame.groupby(["case_id", "tooth_fdi"], sort=False):
        data = np.load(group.iloc[0]["sample_path"], allow_pickle=False)
        labels.append(
            [
                int(_scalar(data["d_positive"]) > 0.5),
                int(_scalar(data["f_positive"]) > 0.5),
            ]
        )
    array = np.asarray(labels, dtype=float)
    positive = array.sum(axis=0)
    negative = len(array) - positive
    weights = negative / np.clip(positive, 1.0, None)
    weights = np.clip(weights, 1.0, float(max_weight))
    return torch.tensor(weights, dtype=torch.float32)
