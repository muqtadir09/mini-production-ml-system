"""Data ingestion, validation, and leak-free chronological partitioning."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from src.features import RAW_FEATURE_COLUMNS, TARGET_COLUMN, engineer_features

logger = logging.getLogger(__name__)

DEFAULT_DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "raw" / "creditcard.csv"


@dataclass(frozen=True)
class TemporalSplitData:
    """Container holding strictly non-overlapping chronological data partitions."""

    X_train: pd.DataFrame
    y_train: np.ndarray
    X_val: pd.DataFrame
    y_val: np.ndarray
    X_test: pd.DataFrame
    y_test: np.ndarray
    raw_train: pd.DataFrame
    raw_val: pd.DataFrame
    raw_test: pd.DataFrame
    split_summary: dict[str, dict[str, float | int]]


def load_raw_data(csv_path: Path = DEFAULT_DATA_PATH) -> pd.DataFrame:
    """Load raw transaction CSV and validate required columns and ordering."""
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Dataset not found at {csv_path}. Run `python -m data.fetch_data` first."
        )

    df = pd.read_csv(csv_path)
    required = [*RAW_FEATURE_COLUMNS, TARGET_COLUMN]
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(f"Dataset missing required columns: {missing}")

    # Enforce deterministic chronological ordering by Time (stable sort preserves intra-second order).
    df = df.sort_values("Time", kind="mergesort").reset_index(drop=True)
    return df


def temporal_train_val_test_split(
    df: pd.DataFrame,
    train_frac: float = 0.70,
    val_frac: float = 0.15,
) -> TemporalSplitData:
    """Split transaction data strictly chronologically without shuffling.

    This eliminates look-ahead bias where future transaction patterns or
    card-compromise bursts leak into earlier training partitions.
    """
    if not (0.0 < train_frac < 1.0 and 0.0 < val_frac < 1.0 and train_frac + val_frac < 1.0):
        raise ValueError("train_frac and val_frac must be positive and sum to < 1.0")

    ordered = df.sort_values("Time", kind="mergesort").reset_index(drop=True)
    n_total = len(ordered)
    train_end = int(n_total * train_frac)
    val_end = int(n_total * (train_frac + val_frac))

    # Avoid splitting exactly inside identical Time seconds if boundary falls mid-second.
    train_cutoff_time = ordered.loc[train_end - 1, "Time"]
    while train_end < val_end - 1 and ordered.loc[train_end, "Time"] == train_cutoff_time:
        train_end += 1

    val_cutoff_time = ordered.loc[val_end - 1, "Time"]
    while val_end < n_total - 1 and ordered.loc[val_end, "Time"] == val_cutoff_time:
        val_end += 1

    raw_train = ordered.iloc[:train_end].copy()
    raw_val = ordered.iloc[train_end:val_end].copy()
    raw_test = ordered.iloc[val_end:].copy()

    # Assert strict chronological separation (zero temporal overlap).
    assert raw_train["Time"].max() < raw_val["Time"].min(), "Temporal overlap between train and val!"
    assert raw_val["Time"].max() < raw_test["Time"].min(), "Temporal overlap between val and test!"

    X_train = engineer_features(raw_train)
    y_train = raw_train[TARGET_COLUMN].to_numpy(dtype=np.int64)

    X_val = engineer_features(raw_val)
    y_val = raw_val[TARGET_COLUMN].to_numpy(dtype=np.int64)

    X_test = engineer_features(raw_test)
    y_test = raw_test[TARGET_COLUMN].to_numpy(dtype=np.int64)

    def _stats(part_df: pd.DataFrame, y: np.ndarray) -> dict[str, float | int]:
        n = len(part_df)
        pos = int(y.sum())
        return {
            "rows": int(n),
            "fraud_count": pos,
            "legit_count": int(n - pos),
            "fraud_rate_pct": round(100.0 * pos / max(n, 1), 4),
            "time_min_sec": float(part_df["Time"].min()),
            "time_max_sec": float(part_df["Time"].max()),
        }

    split_summary = {
        "train": _stats(raw_train, y_train),
        "validation": _stats(raw_val, y_val),
        "test": _stats(raw_test, y_test),
    }
    logger.info("Temporal split summary: %s", split_summary)

    return TemporalSplitData(
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        X_test=X_test,
        y_test=y_test,
        raw_train=raw_train,
        raw_val=raw_val,
        raw_test=raw_test,
        split_summary=split_summary,
    )
