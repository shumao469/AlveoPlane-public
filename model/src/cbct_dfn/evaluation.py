from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    roc_auc_score,
)


def binary_metrics(y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.5) -> dict[str, float]:
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob, dtype=float)
    y_pred = y_prob >= threshold
    tp = int(np.sum((y_pred == 1) & (y_true == 1)))
    tn = int(np.sum((y_pred == 0) & (y_true == 0)))
    fp = int(np.sum((y_pred == 1) & (y_true == 0)))
    fn = int(np.sum((y_pred == 0) & (y_true == 1)))
    result = {
        "accuracy": (tp + tn) / max(tp + tn + fp + fn, 1),
        "sensitivity": tp / max(tp + fn, 1),
        "specificity": tn / max(tn + fp, 1),
        "ppv": tp / max(tp + fp, 1),
        "npv": tn / max(tn + fn, 1),
        "brier": brier_score_loss(y_true, y_prob),
    }
    if len(np.unique(y_true)) == 2:
        result["auroc"] = roc_auc_score(y_true, y_prob)
        result["auprc"] = average_precision_score(y_true, y_prob)
    else:
        result["auroc"] = np.nan
        result["auprc"] = np.nan
    return result


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    err = y_pred - y_true
    return {
        "mae": float(np.mean(np.abs(err))),
        "rmse": float(np.sqrt(np.mean(err**2))),
        "bias": float(np.mean(err)),
        "loa_lower": float(np.mean(err) - 1.96 * np.std(err, ddof=1)) if len(err) > 1 else np.nan,
        "loa_upper": float(np.mean(err) + 1.96 * np.std(err, ddof=1)) if len(err) > 1 else np.nan,
    }


def icc2_1(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Two-way random effects, absolute agreement, single measurement ICC(2,1)."""
    data = np.stack([np.asarray(y_true, float), np.asarray(y_pred, float)], axis=1)
    n, k = data.shape
    if n < 2:
        return np.nan
    grand = data.mean()
    row_means = data.mean(axis=1)
    col_means = data.mean(axis=0)
    msr = k * np.sum((row_means - grand) ** 2) / (n - 1)
    msc = n * np.sum((col_means - grand) ** 2) / (k - 1)
    residual = data - row_means[:, None] - col_means[None, :] + grand
    mse = np.sum(residual**2) / ((n - 1) * (k - 1))
    return float((msr - mse) / (msr + (k - 1) * mse + k * (msc - mse) / n))


def cluster_bootstrap(
    df: pd.DataFrame,
    cluster_col: str,
    metric_fn: Callable[[pd.DataFrame], dict[str, float]],
    n_boot: int = 2000,
    seed: int = 20260717,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    clusters = df[cluster_col].dropna().unique()
    estimates = []
    point = metric_fn(df)
    for _ in range(n_boot):
        sampled = rng.choice(clusters, size=len(clusters), replace=True)
        pieces = []
        for new_id, cluster in enumerate(sampled):
            part = df[df[cluster_col] == cluster].copy()
            part["_bootstrap_cluster"] = new_id
            pieces.append(part)
        boot_df = pd.concat(pieces, ignore_index=True)
        estimates.append(metric_fn(boot_df))
    rows = []
    keys = sorted(point)
    for key in keys:
        values = np.asarray([x.get(key, np.nan) for x in estimates], dtype=float)
        values = values[np.isfinite(values)]
        rows.append({
            "metric": key,
            "estimate": point[key],
            "ci_lower_95": float(np.percentile(values, 2.5)) if values.size else np.nan,
            "ci_upper_95": float(np.percentile(values, 97.5)) if values.size else np.nan,
        })
    return pd.DataFrame(rows)
