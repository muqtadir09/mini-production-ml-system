"""Deterministic, row-level feature engineering shared across training and serving.

All transformations in this module operate strictly row-by-row with zero
cross-row aggregation, ensuring complete immunity to train/test data leakage
and exact parity between offline training and online/batch inference.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

V_COLUMNS: list[str] = [f"V{i}" for i in range(1, 29)]
RAW_FEATURE_COLUMNS: list[str] = ["Time", *V_COLUMNS, "Amount"]
TARGET_COLUMN: str = "Class"

ENGINEERED_COLUMNS: list[str] = [
    "Amount",
    "Amount_Log1p",
    "Amount_Zero_Flag",
    "Hour_Sin",
    "Hour_Cos",
    "V_L2_Norm",
]
MODEL_FEATURE_COLUMNS: list[str] = [*V_COLUMNS, *ENGINEERED_COLUMNS]


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create leakage-free domain features from raw transaction records.

    Parameters
    ----------
    df:
        DataFrame containing at least ``Time``, ``V1``..``V28``, and ``Amount``.

    Returns
    -------
    pd.DataFrame
        Feature matrix ordered strictly by ``MODEL_FEATURE_COLUMNS``.
    """
    missing = [col for col in RAW_FEATURE_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required input columns: {missing}")

    work = df[RAW_FEATURE_COLUMNS].copy()
    for col in RAW_FEATURE_COLUMNS:
        work[col] = pd.to_numeric(work[col], errors="coerce")

    amount_clipped = np.clip(work["Amount"].to_numpy(dtype=np.float64), a_min=0.0, a_max=None)
    time_sec = np.clip(work["Time"].to_numpy(dtype=np.float64), a_min=0.0, a_max=None)
    hour_of_day = (time_sec / 3600.0) % 24.0

    v_matrix = work[V_COLUMNS].to_numpy(dtype=np.float64)
    # Replace non-finite values temporarily for norm computation; SimpleImputer handles NaNs downstream.
    v_safe = np.where(np.isfinite(v_matrix), v_matrix, 0.0)
    v_l2_norm = np.sqrt(np.sum(np.square(v_safe), axis=1))
    # Preserve NaN if all V features were missing so downstream imputer handles it cleanly.
    all_v_missing = np.all(~np.isfinite(v_matrix), axis=1)
    v_l2_norm[all_v_missing] = np.nan

    out = pd.DataFrame(v_matrix, columns=V_COLUMNS, index=df.index)
    out["Amount"] = amount_clipped
    out["Amount_Log1p"] = np.log1p(amount_clipped)
    out["Amount_Zero_Flag"] = np.where(np.isfinite(amount_clipped), (amount_clipped <= 0.0).astype(np.float64), np.nan)
    out["Hour_Sin"] = np.sin(2.0 * np.pi * hour_of_day / 24.0)
    out["Hour_Cos"] = np.cos(2.0 * np.pi * hour_of_day / 24.0)
    out["V_L2_Norm"] = v_l2_norm

    return out[MODEL_FEATURE_COLUMNS]
