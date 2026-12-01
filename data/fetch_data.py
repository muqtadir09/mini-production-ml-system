"""Automated dataset download and verification utility.

Downloads the ULB European Credit Card Fraud Detection dataset from the
public TensorFlow dataset mirror into ``data/raw/creditcard.csv`` and verifies
its integrity (row count, column schema, and class distribution).
"""

from __future__ import annotations

import argparse
import hashlib
import logging
import sys
import urllib.request
from pathlib import Path

import pandas as pd

DATASET_URL = "https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv"
DEFAULT_OUTPUT_PATH = Path(__file__).resolve().parent / "raw" / "creditcard.csv"
EXPECTED_COLUMNS = ["Time", *[f"V{i}" for i in range(1, 29)], "Amount", "Class"]

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("data.fetch_data")


def download_dataset(output_path: Path = DEFAULT_OUTPUT_PATH, force: bool = False) -> Path:
    """Download the dataset if not already present locally."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.exists() and not force:
        logger.info("Dataset already exists at %s (%d bytes)", output_path, output_path.stat().st_size)
        return output_path

    logger.info("Downloading dataset from %s ...", DATASET_URL)
    urllib.request.urlretrieve(DATASET_URL, output_path)
    logger.info("Downloaded to %s (%d bytes)", output_path, output_path.stat().st_size)
    return output_path


def verify_dataset(csv_path: Path) -> dict[str, object]:
    """Validate schema, row count, and class prevalence of the downloaded CSV."""
    df = pd.read_csv(csv_path)
    if list(df.columns) != EXPECTED_COLUMNS:
        raise ValueError(f"Unexpected schema: {list(df.columns)}")

    sha256 = hashlib.sha256(csv_path.read_bytes()).hexdigest()
    fraud_count = int(df["Class"].sum())
    total_rows = int(len(df))
    stats = {
        "rows": total_rows,
        "columns": len(df.columns),
        "fraud_count": fraud_count,
        "fraud_rate_pct": round(100.0 * fraud_count / total_rows, 4),
        "missing_values": int(df.isna().sum().sum()),
        "time_min_sec": float(df["Time"].min()),
        "time_max_sec": float(df["Time"].max()),
        "sha256": sha256,
    }
    logger.info("Dataset verified: %s", stats)
    return stats


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Fetch and verify Credit Card Fraud dataset.")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PATH, help="Destination CSV path")
    parser.add_argument("--force", action="store_true", help="Re-download even if file exists")
    args = parser.parse_args(argv)

    csv_path = download_dataset(args.output, force=args.force)
    verify_dataset(csv_path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
