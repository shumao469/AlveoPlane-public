from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Iterable

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

EPS = 1e-8




def teacher_longitudinal_fallback(batch: dict):
    """Use expert L when available, otherwise ordered D endpoints as in-plane longitudinal hint."""
    import torch
    l = batch["l_endpoints_norm"]
    d = batch["d_endpoints_norm"]
    mask = batch["l_mask"].view(-1, 1, 1) > 0.5
    endpoints = torch.where(mask, l, d)
    valid = torch.ones_like(batch["l_mask"], dtype=torch.float32)
    return endpoints, valid

def batched_endpoint_length_mm(coords_xy, spacing_xy_mm):
    """Return one Euclidean length per batch for B,2,2 coordinates."""
    import torch
    if coords_xy.ndim != 3 or coords_xy.shape[1:] != (2, 2):
        raise ValueError(f"coords_xy must be B,2,2, got {tuple(coords_xy.shape)}")
    spacing = spacing_xy_mm
    if spacing.ndim == 1:
        spacing = spacing.view(1, 2).expand(coords_xy.shape[0], -1)
    if spacing.ndim != 2 or spacing.shape != (coords_xy.shape[0], 2):
        raise ValueError(f"spacing must be B,2, got {tuple(spacing.shape)}")
    delta = (coords_xy[:, 1] - coords_xy[:, 0]) * spacing
    return torch.linalg.vector_norm(delta, dim=-1)

def safe_div(num: float, den: float) -> float:
    return float(num / den) if den else float("nan")


def binary_metrics(
    y_true: Iterable[int],
    y_prob: Iterable[float],
    threshold: float = 0.5,
) -> dict[str, float]:
    y_true = np.asarray(list(y_true), dtype=int)
    y_prob = np.asarray(list(y_prob), dtype=float)
    valid = np.isfinite(y_prob) & np.isfinite(y_true)
    y_true, y_prob = y_true[valid], y_prob[valid]
    if y_true.size == 0:
        return {"n": 0}
    y_pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    out = {
        "n": int(y_true.size),
        "positive_n": int(y_true.sum()),
        "negative_n": int((1 - y_true).sum()),
        "tp": int(tp), "tn": int(tn), "fp": int(fp), "fn": int(fn),
        "sensitivity": safe_div(tp, tp + fn),
        "specificity": safe_div(tn, tn + fp),
        "ppv": safe_div(tp, tp + fp),
        "npv": safe_div(tn, tn + fn),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "brier": float(brier_score_loss(y_true, np.clip(y_prob, 0, 1))),
    }
    if np.unique(y_true).size == 2:
        out["auroc"] = float(roc_auc_score(y_true, y_prob))
        out["auprc"] = float(average_precision_score(y_true, y_prob))
    else:
        out["auroc"] = float("nan")
        out["auprc"] = float("nan")
    return out


def diagnostic_state(d_positive: int | bool, f_positive: int | bool) -> str:
    if bool(d_positive) and bool(f_positive):
        return "D_and_F"
    if bool(d_positive):
        return "D_only"
    if bool(f_positive):
        return "F_only"
    return "N"


def regression_metrics(y_true: Iterable[float], y_pred: Iterable[float]) -> dict[str, float]:
    true = np.asarray(list(y_true), dtype=float)
    pred = np.asarray(list(y_pred), dtype=float)
    valid = np.isfinite(true) & np.isfinite(pred)
    true, pred = true[valid], pred[valid]
    if true.size == 0:
        return {"n": 0}
    diff = pred - true
    sd = float(np.std(diff, ddof=1)) if true.size > 1 else float("nan")
    return {
        "n": int(true.size),
        "mae": float(np.mean(np.abs(diff))),
        "rmse": float(np.sqrt(np.mean(diff**2))),
        "bias": float(np.mean(diff)),
        "loa_lower": float(np.mean(diff) - 1.96 * sd) if np.isfinite(sd) else float("nan"),
        "loa_upper": float(np.mean(diff) + 1.96 * sd) if np.isfinite(sd) else float("nan"),
        "pearson_r": float(np.corrcoef(true, pred)[0, 1]) if true.size > 1 and np.std(true) > 0 and np.std(pred) > 0 else float("nan"),
        "icc_2_1": icc_2_1(true, pred),
    }


def icc_2_1(a: np.ndarray, b: np.ndarray) -> float:
    """Two-way random-effects, absolute-agreement, single-measure ICC(2,1)."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    valid = np.isfinite(a) & np.isfinite(b)
    data = np.stack([a[valid], b[valid]], axis=1)
    n, k = data.shape if data.ndim == 2 else (0, 0)
    if n < 2 or k != 2:
        return float("nan")
    grand = data.mean()
    row_means = data.mean(axis=1)
    col_means = data.mean(axis=0)
    ss_rows = k * np.sum((row_means - grand) ** 2)
    ss_cols = n * np.sum((col_means - grand) ** 2)
    residual = data - row_means[:, None] - col_means[None, :] + grand
    ss_error = np.sum(residual**2)
    ms_rows = ss_rows / (n - 1)
    ms_cols = ss_cols / (k - 1)
    ms_error = ss_error / ((n - 1) * (k - 1))
    denom = ms_rows + (k - 1) * ms_error + k * (ms_cols - ms_error) / n
    return float((ms_rows - ms_error) / denom) if abs(denom) > EPS else float("nan")


def _binary_from_pred_and_score(
    y_true: Iterable[int],
    y_pred: Iterable[int],
    score: Iterable[float],
    calibrated_probability: Iterable[float] | None = None,
) -> dict[str, float]:
    true = np.asarray(list(y_true), dtype=int)
    pred = np.asarray(list(y_pred), dtype=int)
    score = np.asarray(list(score), dtype=float)
    valid = np.isfinite(true) & np.isfinite(pred) & np.isfinite(score)
    true, pred, score = true[valid], pred[valid], score[valid]
    if true.size == 0:
        return {"n": 0}
    tn, fp, fn, tp = confusion_matrix(true, pred, labels=[0, 1]).ravel()
    out = {
        "n": int(true.size), "positive_n": int(true.sum()), "negative_n": int((1-true).sum()),
        "tp": int(tp), "tn": int(tn), "fp": int(fp), "fn": int(fn),
        "sensitivity": safe_div(tp, tp + fn), "specificity": safe_div(tn, tn + fp),
        "ppv": safe_div(tp, tp + fp), "npv": safe_div(tn, tn + fn),
        "accuracy": float(accuracy_score(true, pred)),
        "f1": float(f1_score(true, pred, zero_division=0)),
    }
    if np.unique(true).size == 2:
        out["auroc"] = float(roc_auc_score(true, score))
        out["auprc"] = float(average_precision_score(true, score))
    else:
        out["auroc"] = float("nan"); out["auprc"] = float("nan")
    if calibrated_probability is not None:
        prob = np.asarray(list(calibrated_probability), dtype=float)[valid]
        out["brier"] = float(brier_score_loss(true, np.clip(prob, 0, 1)))
    else:
        out["brier"] = float("nan")
    return out


def summarize_mode(group: pd.DataFrame, d_threshold_mm: float, f_threshold: float) -> dict[str, float | str]:
    row: dict[str, float | str] = {
        "mode": str(group["mode"].iloc[0]),
        "n_samples": int(len(group)),
        "n_patients": int(group["case_id"].nunique()),
        "n_teeth": int(group[["case_id", "tooth_fdi"]].drop_duplicates().shape[0]),
    }
    d_pred = group["D_pred"] if "D_pred" in group else (group["D_pred_length_mm"] > d_threshold_mm).astype(int)
    f_pred = group["F_pred"] if "F_pred" in group else (group["F_probability"] >= f_threshold).astype(int)
    d_prob = group["D_aux_probability"] if "D_aux_probability" in group else None
    d = _binary_from_pred_and_score(
        group["D_true"], d_pred, group["D_pred_length_mm"], calibrated_probability=d_prob
    )
    f = _binary_from_pred_and_score(
        group["F_true"], f_pred, group["F_probability"], calibrated_probability=group["F_probability"]
    )
    row.update({f"D_{k}": v for k, v in d.items()})
    row.update({f"F_{k}": v for k, v in f.items()})
    d_reg = regression_metrics(group["D_true_length_mm"], group["D_pred_length_mm"])
    f_pos = group[group["F_true"] == 1]
    f_reg = regression_metrics(f_pos["F_true_length_mm"], f_pos["F_pred_length_mm"])
    row.update({f"D_length_{k}": v for k, v in d_reg.items()})
    row.update({f"F_positive_length_{k}": v for k, v in f_reg.items()})
    for col in ["P_normal_error_deg", "P_offset_error_mm"]:
        if col in group:
            values = pd.to_numeric(group[col], errors="coerce").dropna()
            if len(values):
                row[f"{col}_mean"] = float(values.mean())
                row[f"{col}_median"] = float(values.median())
                row[f"{col}_p95"] = float(values.quantile(0.95))
    row["diagnosis_accuracy"] = float(np.mean(group["diagnosis_true"] == group["diagnosis_pred"]))
    return row

def cluster_bootstrap(
    df: pd.DataFrame,
    metric_fn: Callable[[pd.DataFrame], dict[str, float]],
    cluster_col: str = "case_id",
    n_boot: int = 2000,
    seed: int = 20260719,
) -> pd.DataFrame:
    """Patient-cluster bootstrap; returns estimate and percentile CIs."""
    clusters = np.asarray(sorted(df[cluster_col].astype(str).unique()))
    estimate = metric_fn(df)
    rng = np.random.default_rng(seed)
    draws: dict[str, list[float]] = {k: [] for k, v in estimate.items() if np.isscalar(v)}
    grouped = {str(k): g.copy() for k, g in df.groupby(df[cluster_col].astype(str), sort=False)}
    for _ in range(int(n_boot)):
        sampled = rng.choice(clusters, size=len(clusters), replace=True)
        parts = []
        for replicate_index, key in enumerate(sampled):
            part = grouped[str(key)].copy()
            # Duplicate patients need unique bootstrap IDs while preserving within-patient teeth.
            part[cluster_col] = f"{key}__boot{replicate_index}"
            parts.append(part)
        boot_df = pd.concat(parts, ignore_index=True)
        result = metric_fn(boot_df)
        for key in draws:
            value = result.get(key, np.nan)
            if np.isscalar(value) and np.isfinite(value):
                draws[key].append(float(value))
    rows = []
    for key, point in estimate.items():
        if not np.isscalar(point):
            continue
        vals = np.asarray(draws.get(key, []), dtype=float)
        rows.append({
            "metric": key,
            "estimate": float(point) if np.isfinite(point) else np.nan,
            "ci_lower": float(np.quantile(vals, 0.025)) if vals.size else np.nan,
            "ci_upper": float(np.quantile(vals, 0.975)) if vals.size else np.nan,
            "bootstrap_valid_n": int(vals.size),
        })
    return pd.DataFrame(rows)


def paired_cluster_bootstrap_difference(
    df: pd.DataFrame,
    mode_a: str,
    mode_b: str,
    metric_fn: Callable[[pd.DataFrame], dict[str, float]],
    cluster_col: str = "case_id",
    n_boot: int = 2000,
    seed: int = 20260719,
) -> pd.DataFrame:
    """Paired patient-cluster bootstrap of mode_b minus mode_a."""
    a = df[df["mode"] == mode_a].copy()
    b = df[df["mode"] == mode_b].copy()
    keys = [c for c in ["sample_index", "case_id", "tooth_fdi", "copy_index"] if c in df.columns]
    if not keys:
        raise ValueError("No pairing columns found.")
    common = a[keys].merge(b[keys], on=keys, how="inner").drop_duplicates()
    a = a.merge(common, on=keys, how="inner")
    b = b.merge(common, on=keys, how="inner")
    clusters = np.asarray(sorted(common[cluster_col].astype(str).unique()))
    rng = np.random.default_rng(seed)
    point_a, point_b = metric_fn(a), metric_fn(b)
    metric_keys = sorted(set(point_a) & set(point_b))
    draws = {k: [] for k in metric_keys if np.isscalar(point_a[k]) and np.isscalar(point_b[k])}
    a_groups = {str(k): g for k, g in a.groupby(a[cluster_col].astype(str), sort=False)}
    b_groups = {str(k): g for k, g in b.groupby(b[cluster_col].astype(str), sort=False)}
    for _ in range(int(n_boot)):
        sampled = rng.choice(clusters, size=len(clusters), replace=True)
        aa, bb = [], []
        for j, key in enumerate(sampled):
            ga = a_groups[str(key)].copy(); gb = b_groups[str(key)].copy()
            ga[cluster_col] = f"{key}__boot{j}"; gb[cluster_col] = f"{key}__boot{j}"
            aa.append(ga); bb.append(gb)
        ma = metric_fn(pd.concat(aa, ignore_index=True))
        mb = metric_fn(pd.concat(bb, ignore_index=True))
        for key in draws:
            va, vb = ma.get(key, np.nan), mb.get(key, np.nan)
            if np.isfinite(va) and np.isfinite(vb):
                draws[key].append(float(vb - va))
    rows = []
    for key in draws:
        values = np.asarray(draws[key], dtype=float)
        delta = float(point_b[key] - point_a[key]) if np.isfinite(point_a[key]) and np.isfinite(point_b[key]) else np.nan
        rows.append({
            "metric": key,
            "mode_a": mode_a,
            "mode_b": mode_b,
            "difference_b_minus_a": delta,
            "ci_lower": float(np.quantile(values, 0.025)) if values.size else np.nan,
            "ci_upper": float(np.quantile(values, 0.975)) if values.size else np.nan,
            "bootstrap_valid_n": int(values.size),
        })
    return pd.DataFrame(rows)


def rotation_matrix(axis: np.ndarray, angle_deg: float) -> np.ndarray:
    axis = np.asarray(axis, dtype=float)
    axis /= max(np.linalg.norm(axis), EPS)
    x, y, z = axis
    theta = math.radians(float(angle_deg))
    c, s, C = math.cos(theta), math.sin(theta), 1 - math.cos(theta)
    return np.array([
        [c + x*x*C, x*y*C - z*s, x*z*C + y*s],
        [y*x*C + z*s, c + y*y*C, y*z*C - x*s],
        [z*x*C - y*s, z*y*C + x*s, c + z*z*C],
    ], dtype=float)


def orthogonal_axes(normal: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    n = np.asarray(normal, dtype=float)
    n /= max(np.linalg.norm(n), EPS)
    basis = np.eye(3)
    ref = basis[np.argmin(np.abs(basis @ n))]
    u = np.cross(n, ref); u /= max(np.linalg.norm(u), EPS)
    v = np.cross(n, u); v /= max(np.linalg.norm(v), EPS)
    return u, v


def perturb_normal(normal: np.ndarray, angle_deg: float, axis_name: str) -> np.ndarray:
    u, v = orthogonal_axes(normal)
    axis = u if axis_name == "u" else v
    out = rotation_matrix(axis, angle_deg) @ np.asarray(normal, dtype=float)
    return out / max(np.linalg.norm(out), EPS)


def threshold_neighborhood(value: float, center: float, width: float) -> bool:
    return bool(np.isfinite(value) and abs(float(value) - float(center)) <= float(width))
