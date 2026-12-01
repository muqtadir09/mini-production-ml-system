"""Integration tests for leak-free splitting, API serving, edge cases, fallback, and drift."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from serving.app import app, state
from serving.predict_batch import run_batch_scoring
from src.data_pipeline import temporal_train_val_test_split
from src.drift import compute_psi
from src.features import RAW_FEATURE_COLUMNS, engineer_features
from src.train import build_preprocessor


def _sample_transaction(transaction_id: str = "TXN-001", fraud_like: bool = False) -> dict[str, object]:
    payload: dict[str, object] = {
        "transaction_id": transaction_id,
        "Time": 155000.0,
        "Amount": 250.0 if fraud_like else 24.50,
    }
    for i in range(1, 29):
        payload[f"V{i}"] = 0.0
    if fraud_like:
        payload["V14"] = -15.2
        payload["V17"] = -12.8
        payload["V12"] = -11.4
        payload["V10"] = -9.5
        payload["V4"] = 6.2
    return payload


def test_temporal_split_strictly_chronological() -> None:
    rng = np.random.default_rng(7)
    n = 120
    data = {
        "Time": np.arange(n, dtype=float) * 100.0,
        "Amount": rng.uniform(1.0, 200.0, size=n),
        "Class": np.zeros(n, dtype=int),
    }
    for i in range(1, 29):
        data[f"V{i}"] = rng.normal(0, 1, size=n)
    data["Class"][10] = 1
    data["Class"][90] = 1
    data["Class"][110] = 1

    df = pd.DataFrame(data).sample(frac=1.0, random_state=42).reset_index(drop=True)
    split = temporal_train_val_test_split(df, train_frac=0.70, val_frac=0.15)

    assert split.raw_train["Time"].max() < split.raw_val["Time"].min()
    assert split.raw_val["Time"].max() < split.raw_test["Time"].min()


def test_preprocessor_leak_free_train_only_fit() -> None:
    rng = np.random.default_rng(42)
    train_df = pd.DataFrame(rng.normal(0, 1, size=(100, len(RAW_FEATURE_COLUMNS))), columns=RAW_FEATURE_COLUMNS)
    train_df["Time"] = np.arange(100, dtype=float)
    train_df["Amount"] = np.abs(train_df["Amount"]) * 50.0

    X_train = engineer_features(train_df)
    prep = build_preprocessor()
    prep.fit(X_train)

    median_before = prep.named_steps["imputer"].statistics_.copy()
    extreme_test = X_train.iloc[:10].copy() + 10000.0
    _ = prep.transform(extreme_test)
    median_after = prep.named_steps["imputer"].statistics_
    np.testing.assert_allclose(median_before, median_after)


def test_api_health_predict_validation_and_outliers() -> None:
    with TestClient(app) as client:
        health_resp = client.get("/health")
        assert health_resp.status_code == 200
        h = health_resp.json()
        assert h["status"] == "healthy"
        assert h["model_loaded"] is True

        # Normal transaction
        r_legit = client.post("/predict", json=_sample_transaction("TXN-LEGIT", fraud_like=False))
        assert r_legit.status_code == 200
        assert 0.0 <= r_legit.json()["fraud_probability"] <= 1.0
        assert r_legit.json()["fallback_used"] is False

        # Fraud-like transaction
        r_fraud = client.post("/predict", json=_sample_transaction("TXN-FRAUD", fraud_like=True))
        assert r_fraud.status_code == 200
        assert r_fraud.json()["fraud_probability"] > r_legit.json()["fraud_probability"]

        # Extreme numeric outlier should not crash or emit NaN
        outlier_payload = _sample_transaction("TXN-OUTLIER", fraud_like=True)
        outlier_payload["Amount"] = 950_000.0
        outlier_payload["V14"] = -75.0
        r_outlier = client.post("/predict", json=outlier_payload)
        assert r_outlier.status_code == 200
        assert np.isfinite(r_outlier.json()["fraud_probability"])

        # Malformed payload rejected cleanly with HTTP 422
        bad_payload = _sample_transaction("TXN-BAD")
        bad_payload["Amount"] = -50.0
        r_bad = client.post("/predict", json=bad_payload)
        assert r_bad.status_code == 422


def test_api_degraded_fallback_mode(monkeypatch) -> None:
    monkeypatch.setenv("FRAUD_FORCE_DEGRADED", "1")
    with TestClient(app) as client:
        h = client.get("/health").json()
        assert h["status"] == "degraded"
        assert h["degraded_mode"] is True

        r = client.post("/predict", json=_sample_transaction("TXN-FALLBACK", fraud_like=True))
        assert r.status_code == 200
        body = r.json()
        assert body["fallback_used"] is True
        assert 0.0 <= body["fraud_probability"] <= 1.0
        assert body["is_fraud"] is True
    # Reset state cleanly after monkeypatch
    monkeypatch.delenv("FRAUD_FORCE_DEGRADED", raising=False)
    state.load()


def test_batch_cli_handles_missing_and_outliers(tmp_path: Path) -> None:
    rows = [
        _sample_transaction("TXN-B1", fraud_like=False),
        _sample_transaction("TXN-B2", fraud_like=True),
        _sample_transaction("TXN-B3-NAN", fraud_like=False),
    ]
    rows[2]["V14"] = np.nan
    rows[2]["Amount"] = 125_000.0

    in_csv = tmp_path / "batch_in.csv"
    out_csv = tmp_path / "batch_out.csv"
    pd.DataFrame(rows).to_csv(in_csv, index=False)

    summary = run_batch_scoring(in_csv, out_csv)
    assert summary["records_processed"] == 3
    assert out_csv.exists()

    out_df = pd.read_csv(out_csv)
    assert list(out_df["transaction_id"]) == ["TXN-B1", "TXN-B2", "TXN-B3-NAN"]
    assert out_df["fraud_probability"].isna().sum() == 0


def test_psi_drift_detection() -> None:
    rng = np.random.default_rng(123)
    ref = rng.normal(0.0, 1.0, size=5000)
    same = rng.normal(0.0, 1.0, size=5000)
    shifted = rng.normal(1.5, 1.4, size=5000)

    assert compute_psi(ref, same) < 0.05
    assert compute_psi(ref, shifted) > 0.25
