"""Comprehensive test evaluation, drift evaluation, and diagnostic figure generation."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import joblib
import matplotlib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    auc,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.data_pipeline import DEFAULT_DATA_PATH, load_raw_data, temporal_train_val_test_split
from src.drift import PSI_CRIT_THRESHOLD, PSI_WARN_THRESHOLD, evaluate_drift
from src.features import MODEL_FEATURE_COLUMNS, RAW_FEATURE_COLUMNS
from src.train import ARTIFACTS_DIR, REPORTS_DIR, compute_metrics

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("src.evaluate")


def _plot_pr_roc(
    y_test: np.ndarray,
    baseline_prob: np.ndarray,
    champion_prob: np.ndarray,
    champion_label: str,
    out_path: Path,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6), dpi=220)

    # Precision-Recall Curve
    ax = axes[0]
    for label, prob, color, ls in [
        ("Baseline (Weighted LogReg)", baseline_prob, "#64748b", "--"),
        (f"Champion ({champion_label})", champion_prob, "#0f4c81", "-"),
    ]:
        prec, rec, _ = precision_recall_curve(y_test, prob)
        pr_auc = average_precision_score(y_test, prob)
        ax.plot(rec, prec, label=f"{label} (PR-AUC = {pr_auc:.4f})", color=color, linestyle=ls, lw=2.2)

    prevalence = float(np.mean(y_test))
    ax.axhline(prevalence, color="#dc2626", linestyle=":", lw=1.4, label=f"No-Skill Baseline ({prevalence:.4f})")
    ax.set_title("Test Precision-Recall Curve", fontsize=11, fontweight="bold")
    ax.set_xlabel("Recall (Fraud Detection Rate)")
    ax.set_ylabel("Precision")
    ax.set_xlim(0.0, 1.02)
    ax.set_ylim(0.0, 1.05)
    ax.grid(alpha=0.25)
    ax.legend(loc="lower left", fontsize=8.5)

    # ROC Curve
    ax = axes[1]
    for label, prob, color, ls in [
        ("Baseline (Weighted LogReg)", baseline_prob, "#64748b", "--"),
        (f"Champion ({champion_label})", champion_prob, "#0f4c81", "-"),
    ]:
        fpr, tpr, _ = roc_curve(y_test, prob)
        roc_auc = auc(fpr, tpr)
        ax.plot(fpr, tpr, label=f"{label} (ROC-AUC = {roc_auc:.4f})", color=color, linestyle=ls, lw=2.2)

    ax.plot([0, 1], [0, 1], color="#94a3b8", linestyle=":", lw=1.3, label="Random (0.5000)")
    ax.set_title("Test ROC Curve", fontsize=11, fontweight="bold")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate (Recall)")
    ax.set_xlim(-0.01, 1.01)
    ax.set_ylim(0.0, 1.03)
    ax.grid(alpha=0.25)
    ax.legend(loc="lower right", fontsize=8.5)

    plt.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def _plot_confusion_and_threshold(
    y_val: np.ndarray,
    val_prob: np.ndarray,
    y_test: np.ndarray,
    test_prob: np.ndarray,
    chosen_threshold: float,
    out_path: Path,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.5), dpi=220)

    # Confusion Matrix on Test
    ax = axes[0]
    y_pred = (test_prob >= chosen_threshold).astype(np.int64)
    cm = confusion_matrix(y_test, y_pred)
    im = ax.imshow(cm, cmap="Blues", aspect="auto")
    ax.set_xticks([0, 1], labels=["Pred Legit (0)", "Pred Fraud (1)"])
    ax.set_yticks([0, 1], labels=["Actual Legit (0)", "Actual Fraud (1)"])
    ax.set_title(f"Test Confusion Matrix (Threshold = {chosen_threshold:.3f})", fontsize=11, fontweight="bold")
    thresh_color = cm.max() / 2.0
    for i in range(2):
        for j in range(2):
            color = "white" if cm[i, j] > thresh_color else "#0f172a"
            ax.text(j, i, f"{cm[i, j]:,}", ha="center", va="center", color=color, fontsize=12, fontweight="bold")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    # Validation Threshold Tradeoff
    ax = axes[1]
    thresholds = np.linspace(0.05, 0.95, 91)
    precs, recs, f1s = [], [], []
    for t in thresholds:
        p = (val_prob >= t).astype(np.int64)
        precs.append(precision_score(y_val, p, zero_division=0))
        recs.append(recall_score(y_val, p, zero_division=0))
        f1s.append(f1_score(y_val, p, zero_division=0))

    ax.plot(thresholds, precs, label="Precision", color="#16a34a", lw=2.0)
    ax.plot(thresholds, recs, label="Recall", color="#2563eb", lw=2.0)
    ax.plot(thresholds, f1s, label="F1-Fraud", color="#0f4c81", lw=2.4)
    ax.axvline(chosen_threshold, color="#dc2626", linestyle="--", lw=1.6, label=f"Tuned Threshold ({chosen_threshold:.3f})")
    ax.set_title("Validation Probability Threshold Tradeoff", fontsize=11, fontweight="bold")
    ax.set_xlabel("Decision Probability Threshold")
    ax.set_ylabel("Score")
    ax.set_xlim(0.05, 0.95)
    ax.set_ylim(0.0, 1.05)
    ax.grid(alpha=0.25)
    ax.legend(loc="lower center", fontsize=8.5)

    plt.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def _plot_importance_and_drift(
    champion_pipe,
    feature_names: list[str],
    natural_drift: pd.DataFrame,
    simulated_drift: pd.DataFrame,
    out_path: Path,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.8), dpi=220)

    # Top 12 Feature Importances
    ax = axes[0]
    clf = champion_pipe.named_steps["clf"]
    if hasattr(clf, "feature_importances_"):
        importances = np.asarray(clf.feature_importances_, dtype=np.float64)
    else:
        importances = np.abs(clf.coef_[0])
    importances = importances / max(float(np.sum(importances)), 1e-9)
    top_idx = np.argsort(importances)[-12:]
    ax.barh(
        [feature_names[i] for i in top_idx],
        importances[top_idx],
        color="#0f4c81",
        alpha=0.9,
    )
    ax.set_title("Top 12 Normalized Feature Importances", fontsize=11, fontweight="bold")
    ax.set_xlabel("Normalized Importance Share")
    ax.grid(axis="x", alpha=0.25)

    # Drift PSI Comparison (Top 10 features by simulated drift)
    ax = axes[1]
    merged = natural_drift[["feature", "psi"]].merge(
        simulated_drift[["feature", "psi"]],
        on="feature",
        suffixes=("_natural_test", "_simulated_shift"),
    )
    top_drift = merged.sort_values("psi_simulated_shift", ascending=True).tail(10)
    y_pos = np.arange(len(top_drift))
    height = 0.36
    ax.barh(y_pos - height / 2, top_drift["psi_natural_test"], height=height, label="Natural Temporal Test", color="#0284c7")
    ax.barh(y_pos + height / 2, top_drift["psi_simulated_shift"], height=height, label="Simulated Covariate Shift", color="#ea580c")
    ax.axvline(PSI_WARN_THRESHOLD, color="#d97706", linestyle="--", lw=1.3, label=f"Warn ({PSI_WARN_THRESHOLD})")
    ax.axvline(PSI_CRIT_THRESHOLD, color="#dc2626", linestyle=":", lw=1.5, label=f"Critical ({PSI_CRIT_THRESHOLD})")
    ax.set_yticks(y_pos, labels=top_drift["feature"])
    ax.set_title("Feature Drift Monitoring (PSI)", fontsize=11, fontweight="bold")
    ax.set_xlabel("Population Stability Index (PSI)")
    ax.grid(axis="x", alpha=0.25)
    ax.legend(loc="lower right", fontsize=8)

    plt.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def evaluate_system(
    data_path: Path = DEFAULT_DATA_PATH,
    artifacts_dir: Path = ARTIFACTS_DIR,
    reports_dir: Path = REPORTS_DIR,
) -> dict[str, object]:
    """Evaluate serialized models on held-out test data and generate diagnostic assets."""
    figures_dir = reports_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)

    metadata = json.loads((artifacts_dir / "model_metadata.json").read_text(encoding="utf-8"))
    champion_pipe = joblib.load(artifacts_dir / "fraud_model_pipeline.joblib")
    baseline_pipe = joblib.load(artifacts_dir / "baseline_model.joblib")
    ref_sample = pd.read_csv(artifacts_dir / "drift_reference_sample.csv.gz")

    df = load_raw_data(data_path)
    split = temporal_train_val_test_split(df)

    fn_cost = float(metadata["cost_assumptions"]["fn_cost_eur"])
    fp_cost = float(metadata["cost_assumptions"]["fp_cost_eur"])
    champ_thresh = float(metadata["decision_threshold"])
    base_thresh = float(metadata["baseline_threshold"])

    base_test_prob = baseline_pipe.predict_proba(split.X_test)[:, 1]
    champ_val_prob = champion_pipe.predict_proba(split.X_val)[:, 1]
    champ_test_prob = champion_pipe.predict_proba(split.X_test)[:, 1]

    base_test_metrics = compute_metrics(
        split.y_test, base_test_prob, threshold=base_thresh, fn_cost=fn_cost, fp_cost=fp_cost
    )
    champ_test_default = compute_metrics(
        split.y_test, champ_test_prob, threshold=0.5, fn_cost=fn_cost, fp_cost=fp_cost
    )
    champ_test_tuned = compute_metrics(
        split.y_test, champ_test_prob, threshold=champ_thresh, fn_cost=fn_cost, fp_cost=fp_cost
    )

    # Evaluate natural temporal drift (Train -> Test) and simulated production drift
    natural_drift = evaluate_drift(ref_sample, split.X_test, MODEL_FEATURE_COLUMNS)
    drifted_test = split.X_test.copy()
    drifted_test["Amount"] = drifted_test["Amount"] * 1.65 + 25.0
    drifted_test["Amount_Log1p"] = np.log1p(np.clip(drifted_test["Amount"], 0.0, None))
    drifted_test["V14"] = drifted_test["V14"] - 0.85
    drifted_test["V4"] = drifted_test["V4"] + 0.70
    simulated_drift = evaluate_drift(ref_sample, drifted_test, MODEL_FEATURE_COLUMNS)

    natural_drift.to_csv(reports_dir / "drift_natural_test.csv", index=False)
    simulated_drift.to_csv(reports_dir / "drift_simulated_shift.csv", index=False)

    # Generate diagnostic plots
    _plot_pr_roc(
        split.y_test,
        base_test_prob,
        champ_test_prob,
        metadata["champion_model"],
        figures_dir / "pr_roc_curves.png",
    )
    _plot_confusion_and_threshold(
        split.y_val,
        champ_val_prob,
        split.y_test,
        champ_test_prob,
        champ_thresh,
        figures_dir / "confusion_and_threshold.png",
    )
    _plot_importance_and_drift(
        champion_pipe,
        MODEL_FEATURE_COLUMNS,
        natural_drift,
        simulated_drift,
        figures_dir / "feature_importance_and_drift.png",
    )

    # Create sample batch CSV (200 rows from Test: all frauds in Test + remaining legit sample) for demos/tests
    raw_test_with_id = split.raw_test.copy().reset_index(drop=True)
    raw_test_with_id.insert(0, "transaction_id", [f"TXN-{i:06d}" for i in range(len(raw_test_with_id))])
    frauds = raw_test_with_id[raw_test_with_id["Class"] == 1]
    legits = raw_test_with_id[raw_test_with_id["Class"] == 0].sample(
        n=max(200 - len(frauds), 100), random_state=42
    )
    sample_df = pd.concat([frauds, legits], ignore_index=True).sample(frac=1.0, random_state=42)
    sample_path = Path(__file__).resolve().parent.parent / "data" / "sample_transactions.csv"
    sample_df[["transaction_id", *RAW_FEATURE_COLUMNS]].to_csv(sample_path, index=False)

    eval_summary = {
        "champion_model": metadata["champion_model"],
        "decision_threshold": champ_thresh,
        "baseline_threshold": base_thresh,
        "test_rows": int(len(split.y_test)),
        "test_fraud_count": int(np.sum(split.y_test)),
        "baseline_test_metrics": base_test_metrics,
        "champion_test_default_0.5": champ_test_default,
        "champion_test_tuned": champ_test_tuned,
        "natural_drift_alerts": int(np.sum(natural_drift["status"] != "STABLE")),
        "natural_max_psi": float(natural_drift["psi"].max()),
        "simulated_drift_critical": int(np.sum(simulated_drift["status"] == "CRITICAL")),
        "simulated_max_psi": float(simulated_drift["psi"].max()),
    }
    (reports_dir / "test_evaluation.json").write_text(json.dumps(eval_summary, indent=2), encoding="utf-8")
    logger.info("Test evaluation summary: %s", eval_summary)
    return eval_summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate trained fraud detection artifacts on test partition.")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA_PATH)
    parser.add_argument("--artifacts-dir", type=Path, default=ARTIFACTS_DIR)
    parser.add_argument("--reports-dir", type=Path, default=REPORTS_DIR)
    args = parser.parse_args(argv)
    evaluate_system(args.data, args.artifacts_dir, args.reports_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
