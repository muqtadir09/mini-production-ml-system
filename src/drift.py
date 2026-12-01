"""Feature and prediction drift monitoring utilities (PSI & Kolmogorov-Smirnov)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

EPS = 1e-4
PSI_WARN_THRESHOLD = 0.10
PSI_CRIT_THRESHOLD = 0.25


def compute_psi(reference: np.ndarray, current: np.ndarray, n_bins: int = 10) -> float:
    """Compute Population Stability Index (PSI) between reference and current arrays."""
    ref = reference[np.isfinite(reference)]
    cur = current[np.isfinite(current)]
    if len(ref) == 0 or len(cur) == 0:
        return 0.0

    quantiles = np.linspace(0.0, 1.0, n_bins + 1)
    edges = np.quantile(ref, quantiles)
    edges = np.unique(edges)
    if len(edges) < 3:
        return 0.0

    edges[0] = -np.inf
    edges[-1] = np.inf

    ref_counts, _ = np.histogram(ref, bins=edges)
    cur_counts, _ = np.histogram(cur, bins=edges)

    ref_pct = np.clip(ref_counts / max(len(ref), 1), EPS, None)
    cur_pct = np.clip(cur_counts / max(len(cur), 1), EPS, None)

    return float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))


def compute_ks(reference: np.ndarray, current: np.ndarray) -> tuple[float, float]:
    """Run two-sample Kolmogorov-Smirnov test between reference and current arrays."""
    ref = reference[np.isfinite(reference)]
    cur = current[np.isfinite(current)]
    if len(ref) == 0 or len(cur) == 0:
        return 0.0, 1.0
    res = ks_2samp(ref, cur)
    return float(res.statistic), float(res.pvalue)


def build_drift_reference(
    X_train: pd.DataFrame,
    json_path: Path,
    sample_path: Path,
    sample_size: int = 5000,
    random_state: int = 42,
) -> dict[str, dict[str, float]]:
    """Persist training feature summary stats and a deterministic reference subsample."""
    json_path.parent.mkdir(parents=True, exist_ok=True)
    summary: dict[str, dict[str, float]] = {}
    for col in X_train.columns:
        vals = X_train[col].to_numpy(dtype=np.float64)
        vals = vals[np.isfinite(vals)]
        summary[col] = {
            "mean": float(np.mean(vals)),
            "std": float(np.std(vals)),
            "median": float(np.median(vals)),
            "p01": float(np.quantile(vals, 0.01)),
            "p99": float(np.quantile(vals, 0.99)),
        }

    json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    n_sample = min(sample_size, len(X_train))
    ref_sample = X_train.sample(n=n_sample, random_state=random_state)
    ref_sample.to_csv(sample_path, index=False, compression="gzip")
    return summary


def evaluate_drift(
    reference_df: pd.DataFrame,
    current_df: pd.DataFrame,
    features: list[str] | None = None,
) -> pd.DataFrame:
    """Compute PSI, KS statistic, mean shift, and severity status per feature."""
    cols = features or list(reference_df.columns)
    rows: list[dict[str, object]] = []
    for col in cols:
        ref = reference_df[col].to_numpy(dtype=np.float64)
        cur = current_df[col].to_numpy(dtype=np.float64)
        psi = compute_psi(ref, cur)
        ks_stat, ks_pval = compute_ks(ref, cur)
        ref_std = float(np.nanstd(ref)) or 1.0
        mean_shift_z = float((np.nanmean(cur) - np.nanmean(ref)) / ref_std)

        if psi >= PSI_CRIT_THRESHOLD:
            status = "CRITICAL"
        elif psi >= PSI_WARN_THRESHOLD:
            status = "WARNING"
        else:
            status = "STABLE"

        rows.append(
            {
                "feature": col,
                "psi": round(psi, 5),
                "ks_stat": round(ks_stat, 5),
                "ks_pvalue": float(f"{ks_pval:.3e}"),
                "mean_shift_z": round(mean_shift_z, 4),
                "status": status,
            }
        )

    report = pd.DataFrame(rows).sort_values("psi", ascending=False).reset_index(drop=True)
    return report
