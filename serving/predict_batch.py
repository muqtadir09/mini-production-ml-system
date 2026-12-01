"""Production CLI batch scoring script for vectorized transaction fraud scoring."""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from serving.app import DEFAULT_METADATA_PATH, DEFAULT_MODEL_PATH, classify_risk_tier, heuristic_fallback_probabilities
from src.features import RAW_FEATURE_COLUMNS, engineer_features

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("serving.predict_batch")


def run_batch_scoring(
    input_path: Path,
    output_path: Path,
    model_path: Path = DEFAULT_MODEL_PATH,
    metadata_path: Path = DEFAULT_METADATA_PATH,
    threshold_override: float | None = None,
    chunk_size: int = 50_000,
) -> dict[str, object]:
    """Run vectorized batch scoring on an unseen CSV file and write predictions."""
    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")

    metadata = json.loads(metadata_path.read_text(encoding="utf-8")) if metadata_path.exists() else {}
    threshold = (
        float(threshold_override)
        if threshold_override is not None
        else float(metadata.get("decision_threshold", 0.5))
    )
    prior_rate = float(metadata.get("prior_fraud_rate", 0.0017))
    model_version = str(metadata.get("model_version", "1.0.0"))

    pipeline = None
    fallback_mode = False
    try:
        pipeline = joblib.load(model_path)
    except Exception as exc:
        logger.error("Failed to load model %s; switching to heuristic fallback: %s", model_path, exc)
        fallback_mode = True

    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.exists():
        output_path.unlink()

    t0 = time.perf_counter()
    total_rows = 0
    total_flagged = 0
    fallback_chunks = 0
    row_offset = 0

    for chunk_idx, chunk in enumerate(pd.read_csv(input_path, chunksize=chunk_size)):
        missing = [c for c in RAW_FEATURE_COLUMNS if c not in chunk.columns]
        if missing:
            raise ValueError(f"Input CSV missing required columns: {missing}")

        if "transaction_id" in chunk.columns:
            txn_ids = chunk["transaction_id"].astype(str).tolist()
        else:
            txn_ids = [f"ROW-{row_offset + i:07d}" for i in range(len(chunk))]

        used_fallback = fallback_mode
        if not fallback_mode and pipeline is not None:
            try:
                features = engineer_features(chunk)
                probs = pipeline.predict_proba(features)[:, 1]
                if not np.all(np.isfinite(probs)):
                    raise ValueError("Non-finite prediction values encountered.")
            except Exception as exc:
                logger.warning("Chunk %d failed primary scoring (%s); using fallback.", chunk_idx, exc)
                probs = heuristic_fallback_probabilities(chunk, prior_rate=prior_rate)
                used_fallback = True
        else:
            probs = heuristic_fallback_probabilities(chunk, prior_rate=prior_rate)

        probs = np.clip(probs, 0.0, 1.0)
        is_fraud = probs >= threshold
        risk_tiers = [classify_risk_tier(float(p), threshold) for p in probs]

        out_df = pd.DataFrame(
            {
                "transaction_id": txn_ids,
                "fraud_probability": np.round(probs, 6),
                "is_fraud": is_fraud.astype(bool),
                "risk_tier": risk_tiers,
                "decision_threshold": threshold,
                "model_version": model_version,
                "fallback_used": used_fallback,
            }
        )
        out_df.to_csv(output_path, mode="a", header=(chunk_idx == 0), index=False)

        total_rows += len(chunk)
        total_flagged += int(np.sum(is_fraud))
        if used_fallback:
            fallback_chunks += 1
        row_offset += len(chunk)

    elapsed_sec = max(time.perf_counter() - t0, 1e-6)
    throughput = total_rows / elapsed_sec
    summary = {
        "input_path": str(input_path),
        "output_path": str(output_path),
        "records_processed": total_rows,
        "flagged_fraud": total_flagged,
        "flagged_rate_pct": round(100.0 * total_flagged / max(total_rows, 1), 4),
        "elapsed_seconds": round(elapsed_sec, 4),
        "throughput_records_per_sec": round(throughput, 1),
        "fallback_chunks": fallback_chunks,
    }
    logger.info("Batch scoring complete: %s", summary)
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Batch fraud scoring CLI.")
    parser.add_argument("--input", type=Path, required=True, help="Input CSV with transaction records")
    parser.add_argument("--output", type=Path, required=True, help="Output CSV path for scored predictions")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--metadata", type=Path, default=DEFAULT_METADATA_PATH)
    parser.add_argument("--threshold", type=float, default=None)
    parser.add_argument("--chunk-size", type=int, default=50_000)
    args = parser.parse_args(argv)

    run_batch_scoring(
        input_path=args.input,
        output_path=args.output,
        model_path=args.model,
        metadata_path=args.metadata,
        threshold_override=args.threshold,
        chunk_size=args.chunk_size,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
