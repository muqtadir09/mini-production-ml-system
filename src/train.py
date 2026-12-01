"""Model training, imbalance handling, validation threshold tuning, and serialization."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler
from xgboost import XGBClassifier

from src.data_pipeline import DEFAULT_DATA_PATH, load_raw_data, temporal_train_val_test_split
from src.drift import build_drift_reference
from src.features import MODEL_FEATURE_COLUMNS

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("src.train")

ARTIFACTS_DIR = Path(__file__).resolve().parent.parent / "artifacts"
REPORTS_DIR = Path(__file__).resolve().parent.parent / "reports"
RANDOM_STATE = 42


def build_preprocessor() -> Pipeline:
    """Create leak-free preprocessing pipeline (median imputation + robust scaling)."""
    return Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", RobustScaler()),
        ]
    )


def compute_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.5,
    fn_cost: float = 122.0,
    fp_cost: float = 5.0,
) -> dict[str, float]:
    """Compute imbalance-aware classification and business cost metrics."""
    y_pred = (y_prob >= threshold).astype(np.int64)
    pr_auc = float(average_precision_score(y_true, y_prob))
    roc_auc = float(roc_auc_score(y_true, y_prob))
    precision_fraud = float(precision_score(y_true, y_pred, zero_division=0))
    recall_fraud = float(recall_score(y_true, y_pred, zero_division=0))
    f1_fraud = float(f1_score(y_true, y_pred, zero_division=0))
    f1_macro = float(f1_score(y_true, y_pred, average="macro", zero_division=0))

    fp = int(np.sum((y_pred == 1) & (y_true == 0)))
    fn = int(np.sum((y_pred == 0) & (y_true == 1)))
    tp = int(np.sum((y_pred == 1) & (y_true == 1)))
    tn = int(np.sum((y_pred == 0) & (y_true == 0)))
    total_cost = float(fn * fn_cost + fp * fp_cost)

    # Recall at >= 80% precision operating point
    prec_curve, rec_curve, _ = precision_recall_curve(y_true, y_prob)
    valid = prec_curve >= 0.80
    recall_at_80_prec = float(np.max(rec_curve[valid])) if np.any(valid) else 0.0

    return {
        "pr_auc": round(pr_auc, 5),
        "roc_auc": round(roc_auc, 5),
        "precision_fraud": round(precision_fraud, 5),
        "recall_fraud": round(recall_fraud, 5),
        "f1_fraud": round(f1_fraud, 5),
        "f1_macro": round(f1_macro, 5),
        "recall_at_80_precision": round(recall_at_80_prec, 5),
        "expected_cost_eur": round(total_cost, 2),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
    }


def tune_threshold(
    y_val: np.ndarray,
    val_prob: np.ndarray,
    fn_cost: float = 122.0,
    fp_cost: float = 5.0,
) -> dict[str, float]:
    """Tune decision probability threshold strictly on the validation set."""
    grid = np.concatenate([np.linspace(0.05, 0.98, 187), np.array([0.985, 0.99, 0.995, 0.998])])
    best_f1 = -1.0
    best_f1_thresh = 0.5
    best_cost = float("inf")
    best_cost_thresh = 0.5

    for thresh in grid:
        y_pred = (val_prob >= thresh).astype(np.int64)
        f1 = float(f1_score(y_val, y_pred, zero_division=0))
        if f1 > best_f1:
            best_f1 = f1
            best_f1_thresh = float(thresh)

        fp = int(np.sum((y_pred == 1) & (y_val == 0)))
        fn = int(np.sum((y_pred == 0) & (y_val == 1)))
        cost = fn * fn_cost + fp * fp_cost
        if cost < best_cost:
            best_cost = float(cost)
            best_cost_thresh = float(thresh)

    return {
        "best_f1_threshold": round(best_f1_thresh, 4),
        "best_val_f1_fraud": round(best_f1, 5),
        "best_cost_threshold": round(best_cost_thresh, 4),
        "best_val_cost_eur": round(best_cost, 2),
    }


def train_and_export(
    data_path: Path = DEFAULT_DATA_PATH,
    artifacts_dir: Path = ARTIFACTS_DIR,
    reports_dir: Path = REPORTS_DIR,
) -> dict[str, object]:
    """Run end-to-end training, validation selection, threshold tuning, and export."""
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    df = load_raw_data(data_path)
    split = temporal_train_val_test_split(df)

    n_neg = int(np.sum(split.y_train == 0))
    n_pos = int(np.sum(split.y_train == 1))
    scale_pos_weight = float(n_neg / max(n_pos, 1))
    prior_fraud_rate = float(n_pos / len(split.y_train))
    avg_fraud_amount = float(split.raw_train.loc[split.raw_train["Class"] == 1, "Amount"].mean())
    fn_cost = round(avg_fraud_amount, 2)
    fp_cost = 5.0

    logger.info(
        "Train imbalance: pos=%d, neg=%d, scale_pos_weight=%.2f, avg_fraud_amount=%.2f EUR",
        n_pos,
        n_neg,
        scale_pos_weight,
        fn_cost,
    )

    candidates: dict[str, Pipeline] = {
        "dummy_stratified": Pipeline(
            [
                ("preprocess", build_preprocessor()),
                ("clf", DummyClassifier(strategy="stratified", random_state=RANDOM_STATE)),
            ]
        ),
        "logistic_regression_weighted": Pipeline(
            [
                ("preprocess", build_preprocessor()),
                (
                    "clf",
                    LogisticRegression(
                        class_weight="balanced",
                        C=0.5,
                        max_iter=1000,
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        ),
        "random_forest_weighted": Pipeline(
            [
                ("preprocess", build_preprocessor()),
                (
                    "clf",
                    RandomForestClassifier(
                        n_estimators=200,
                        max_depth=12,
                        min_samples_leaf=4,
                        class_weight="balanced_subsample",
                        n_jobs=-1,
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        ),
        "xgboost_weighted": Pipeline(
            [
                ("preprocess", build_preprocessor()),
                (
                    "clf",
                    XGBClassifier(
                        n_estimators=300,
                        max_depth=5,
                        learning_rate=0.05,
                        subsample=0.85,
                        colsample_bytree=0.85,
                        scale_pos_weight=scale_pos_weight,
                        max_delta_step=1,
                        reg_lambda=5.0,
                        eval_metric="aucpr",
                        tree_method="hist",
                        n_jobs=-1,
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        ),
        "lightgbm_weighted": Pipeline(
            [
                ("preprocess", build_preprocessor()),
                (
                    "clf",
                    LGBMClassifier(
                        n_estimators=300,
                        max_depth=5,
                        num_leaves=31,
                        learning_rate=0.03,
                        subsample=0.85,
                        colsample_bytree=0.85,
                        min_child_samples=50,
                        min_child_weight=10.0,
                        reg_lambda=10.0,
                        scale_pos_weight=min(scale_pos_weight, 50.0),
                        n_jobs=-1,
                        random_state=RANDOM_STATE,
                        verbose=-1,
                    ),
                ),
            ]
        ),
    }

    val_results: dict[str, dict[str, object]] = {}
    trained_pipelines: dict[str, Pipeline] = {}

    for name, pipe in candidates.items():
        logger.info("Training candidate model: %s", name)
        pipe.fit(split.X_train, split.y_train)
        trained_pipelines[name] = pipe

        val_prob = pipe.predict_proba(split.X_val)[:, 1]
        default_metrics = compute_metrics(
            split.y_val, val_prob, threshold=0.5, fn_cost=fn_cost, fp_cost=fp_cost
        )
        thresh_info = tune_threshold(split.y_val, val_prob, fn_cost=fn_cost, fp_cost=fp_cost)
        tuned_metrics = compute_metrics(
            split.y_val,
            val_prob,
            threshold=thresh_info["best_f1_threshold"],
            fn_cost=fn_cost,
            fp_cost=fp_cost,
        )
        val_results[name] = {
            "default_0.5": default_metrics,
            "threshold_tuning": thresh_info,
            "tuned_val": tuned_metrics,
        }
        logger.info(
            "Validation [%s] PR-AUC=%.5f | ROC-AUC=%.5f | Tuned F1-Fraud=%.5f @ thresh=%.3f",
            name,
            default_metrics["pr_auc"],
            default_metrics["roc_auc"],
            tuned_metrics["f1_fraud"],
            thresh_info["best_f1_threshold"],
        )

    # Select champion strictly by Validation PR-AUC among trained ML models (excluding dummy).
    ml_names = [n for n in candidates if n != "dummy_stratified"]
    champion_name = max(ml_names, key=lambda n: val_results[n]["default_0.5"]["pr_auc"])
    champion_pipe = trained_pipelines[champion_name]
    champion_threshold = float(val_results[champion_name]["threshold_tuning"]["best_f1_threshold"])

    logger.info("Champion selected on Validation PR-AUC: %s (threshold=%.4f)", champion_name, champion_threshold)

    # Save artifacts
    champion_path = artifacts_dir / "fraud_model_pipeline.joblib"
    baseline_path = artifacts_dir / "baseline_model.joblib"
    joblib.dump(champion_pipe, champion_path, compress=3)
    joblib.dump(trained_pipelines["logistic_regression_weighted"], baseline_path, compress=3)

    # Save drift reference from strictly training partition
    build_drift_reference(
        split.X_train,
        json_path=artifacts_dir / "drift_reference.json",
        sample_path=artifacts_dir / "drift_reference_sample.csv.gz",
    )

    metadata = {
        "model_version": "1.0.0",
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "champion_model": champion_name,
        "baseline_model": "logistic_regression_weighted",
        "decision_threshold": champion_threshold,
        "baseline_threshold": float(
            val_results["logistic_regression_weighted"]["threshold_tuning"]["best_f1_threshold"]
        ),
        "feature_columns": MODEL_FEATURE_COLUMNS,
        "scale_pos_weight": round(scale_pos_weight, 4),
        "prior_fraud_rate": round(prior_fraud_rate, 6),
        "cost_assumptions": {"fn_cost_eur": fn_cost, "fp_cost_eur": fp_cost},
        "split_summary": split.split_summary,
        "validation_comparison": val_results,
    }
    metadata_path = artifacts_dir / "model_metadata.json"
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    # Save concise validation summary CSV
    summary_rows = []
    for name, res in val_results.items():
        summary_rows.append(
            {
                "model": name,
                "val_pr_auc": res["default_0.5"]["pr_auc"],
                "val_roc_auc": res["default_0.5"]["roc_auc"],
                "tuned_threshold": res["threshold_tuning"]["best_f1_threshold"],
                "val_precision": res["tuned_val"]["precision_fraud"],
                "val_recall": res["tuned_val"]["recall_fraud"],
                "val_f1_fraud": res["tuned_val"]["f1_fraud"],
                "val_f1_macro": res["tuned_val"]["f1_macro"],
                "val_recall_at_80p": res["default_0.5"]["recall_at_80_precision"],
                "val_cost_eur": res["tuned_val"]["expected_cost_eur"],
            }
        )
    pd.DataFrame(summary_rows).to_csv(reports_dir / "validation_comparison.csv", index=False)
    logger.info("Artifacts serialized to %s", artifacts_dir)
    return metadata


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train fraud detection models and serialize artifacts.")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA_PATH)
    parser.add_argument("--artifacts-dir", type=Path, default=ARTIFACTS_DIR)
    parser.add_argument("--reports-dir", type=Path, default=REPORTS_DIR)
    args = parser.parse_args(argv)
    train_and_export(args.data, args.artifacts_dir, args.reports_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
