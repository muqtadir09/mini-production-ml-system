"""Empirical latency and throughput benchmarking for Online API and Batch CLI."""

from __future__ import annotations

import argparse
import json
import logging
import os
import socket
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from serving.predict_batch import run_batch_scoring
from src.data_pipeline import DEFAULT_DATA_PATH, load_raw_data, temporal_train_val_test_split
from src.features import RAW_FEATURE_COLUMNS

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("serving.benchmark")

BASE_DIR = Path(__file__).resolve().parent.parent
REPORTS_DIR = BASE_DIR / "reports"


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _wait_for_health(base_url: str, timeout_sec: float = 20.0) -> None:
    deadline = time.time() + timeout_sec
    while time.time() < deadline:
        try:
            r = httpx.get(f"{base_url}/health", timeout=1.5)
            if r.status_code == 200:
                return
        except Exception:
            pass
        time.sleep(0.25)
    raise RuntimeError(f"API server at {base_url} failed to become ready within {timeout_sec}s.")


def _plot_latency(latencies_ms: np.ndarray, stats: dict[str, float], out_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.2), dpi=220)

    ax = axes[0]
    upper = float(np.percentile(latencies_ms, 99.5))
    clipped = latencies_ms[latencies_ms <= max(upper * 1.15, 1.0)]
    ax.hist(clipped, bins=35, color="#0f4c81", alpha=0.85, edgecolor="white")
    ax.axvline(stats["p50_ms"], color="#16a34a", linestyle="--", lw=1.8, label=f"p50 = {stats['p50_ms']:.2f} ms")
    ax.axvline(stats["p95_ms"], color="#d97706", linestyle="--", lw=1.8, label=f"p95 = {stats['p95_ms']:.2f} ms")
    ax.axvline(stats["p99_ms"], color="#dc2626", linestyle=":", lw=2.0, label=f"p99 = {stats['p99_ms']:.2f} ms")
    ax.set_title("Online /predict Latency Distribution (HTTP Round-Trip)", fontsize=10.5, fontweight="bold")
    ax.set_xlabel("Latency (ms)")
    ax.set_ylabel("Request Count")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8.5)

    ax = axes[1]
    sorted_lat = np.sort(latencies_ms)
    cdf = np.arange(1, len(sorted_lat) + 1) / len(sorted_lat) * 100.0
    ax.plot(sorted_lat, cdf, color="#0f4c81", lw=2.2)
    ax.axhline(95.0, color="#d97706", linestyle="--", lw=1.2, label="95th Percentile")
    ax.axhline(99.0, color="#dc2626", linestyle=":", lw=1.4, label="99th Percentile")
    ax.set_title("Empirical Latency CDF", fontsize=10.5, fontweight="bold")
    ax.set_xlabel("Latency (ms)")
    ax.set_ylabel("Cumulative Percentage (%)")
    ax.set_xlim(0, max(stats["p99_ms"] * 1.4, 5.0))
    ax.set_ylim(0, 102)
    ax.grid(alpha=0.25)
    ax.legend(loc="lower right", fontsize=8.5)

    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def run_benchmarks(n_requests: int = 500, data_path: Path = DEFAULT_DATA_PATH) -> dict[str, object]:
    """Benchmark live FastAPI online latency and vectorized batch CLI throughput."""
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    df = load_raw_data(data_path)
    split = temporal_train_val_test_split(df)
    sample_rows = split.raw_test[RAW_FEATURE_COLUMNS].head(n_requests + 25).reset_index(drop=True)

    port = _find_free_port()
    base_url = f"http://127.0.0.1:{port}"
    env = os.environ.copy()
    env["PYTHONPATH"] = str(BASE_DIR)

    proc = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "serving.app:app", "--host", "127.0.0.1", "--port", str(port), "--log-level", "warning"],
        cwd=str(BASE_DIR),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )

    try:
        _wait_for_health(base_url)
        with httpx.Client(
            base_url=base_url,
            timeout=10.0,
            limits=httpx.Limits(max_connections=32, max_keepalive_connections=32),
        ) as client:
            health_payload = client.get("/health").json()

            # Warmup 20 requests
            for i in range(20):
                row = sample_rows.iloc[i].to_dict()
                row["transaction_id"] = f"WARMUP-{i}"
                client.post("/predict", json=row).raise_for_status()

            # Timed single-transaction HTTP requests
            latencies_ms: list[float] = []
            t_wall_start = time.perf_counter()
            for i in range(n_requests):
                row = sample_rows.iloc[20 + (i % len(sample_rows[20:]))].to_dict()
                row["transaction_id"] = f"BENCH-{i:05d}"
                t0 = time.perf_counter()
                resp = client.post("/predict", json=row)
                resp.raise_for_status()
                latencies_ms.append((time.perf_counter() - t0) * 1000.0)
            total_wall_sec = time.perf_counter() - t_wall_start

            # Concurrent load benchmark (16 parallel clients, n_requests total HTTP calls)
            concurrent_workers = 16
            concurrent_payloads = []
            for i in range(n_requests):
                row = sample_rows.iloc[20 + (i % len(sample_rows[20:]))].to_dict()
                row["transaction_id"] = f"CONC-{i:05d}"
                concurrent_payloads.append(row)

            def _send_one(payload: dict[str, object]) -> float:
                t_req = time.perf_counter()
                r = client.post("/predict", json=payload)
                r.raise_for_status()
                return (time.perf_counter() - t_req) * 1000.0

            t_conc_start = time.perf_counter()
            with ThreadPoolExecutor(max_workers=concurrent_workers) as pool:
                concurrent_latencies_ms = list(pool.map(_send_one, concurrent_payloads))
            conc_wall_sec = time.perf_counter() - t_conc_start

            # Micro-batch API benchmark (100 records/call x 20 calls)
            batch_latencies_ms: list[float] = []
            batch_records = []
            for i in range(100):
                row = sample_rows.iloc[i % len(sample_rows)].to_dict()
                row["transaction_id"] = f"MB-{i:03d}"
                batch_records.append(row)
            for _ in range(20):
                t0 = time.perf_counter()
                resp = client.post("/predict/batch", json={"transactions": batch_records})
                resp.raise_for_status()
                batch_latencies_ms.append((time.perf_counter() - t0) * 1000.0)

            metrics_snapshot = client.get("/metrics").json()
    finally:
        proc.terminate()
        proc.wait(timeout=10)

    lat_arr = np.asarray(latencies_ms, dtype=np.float64)
    online_stats = {
        "n_requests": n_requests,
        "p50_ms": round(float(np.percentile(lat_arr, 50)), 3),
        "p95_ms": round(float(np.percentile(lat_arr, 95)), 3),
        "p99_ms": round(float(np.percentile(lat_arr, 99)), 3),
        "mean_ms": round(float(np.mean(lat_arr)), 3),
        "min_ms": round(float(np.min(lat_arr)), 3),
        "max_ms": round(float(np.max(lat_arr)), 3),
        "sequential_rps": round(float(n_requests / total_wall_sec), 1),
    }

    conc_arr = np.asarray(concurrent_latencies_ms, dtype=np.float64)
    concurrent_stats = {
        "n_requests": n_requests,
        "concurrency": concurrent_workers,
        "p50_ms": round(float(np.percentile(conc_arr, 50)), 3),
        "p95_ms": round(float(np.percentile(conc_arr, 95)), 3),
        "p99_ms": round(float(np.percentile(conc_arr, 99)), 3),
        "mean_ms": round(float(np.mean(conc_arr)), 3),
        "concurrent_rps": round(float(n_requests / conc_wall_sec), 1),
    }

    batch_lat_arr = np.asarray(batch_latencies_ms, dtype=np.float64)
    microbatch_stats = {
        "batch_size": 100,
        "n_calls": 20,
        "p50_ms": round(float(np.percentile(batch_lat_arr, 50)), 3),
        "p95_ms": round(float(np.percentile(batch_lat_arr, 95)), 3),
        "p99_ms": round(float(np.percentile(batch_lat_arr, 99)), 3),
        "effective_records_per_sec": round(float(100.0 / (np.mean(batch_lat_arr) / 1000.0)), 1),
    }

    # Batch CLI benchmark on full chronological Test partition
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_in = Path(tmpdir) / "test_input.csv"
        tmp_out = Path(tmpdir) / "test_predictions.csv"
        test_in_df = split.raw_test[RAW_FEATURE_COLUMNS].copy().reset_index(drop=True)
        test_in_df.insert(0, "transaction_id", [f"TEST-{i:06d}" for i in range(len(test_in_df))])
        test_in_df.to_csv(tmp_in, index=False)
        batch_cli_stats = run_batch_scoring(tmp_in, tmp_out)

    _plot_latency(lat_arr, online_stats, REPORTS_DIR / "figures" / "latency_benchmark.png")

    results = {
        "health_snapshot": health_payload,
        "online_single_predict": online_stats,
        "online_concurrent_load": concurrent_stats,
        "online_microbatch_100": microbatch_stats,
        "batch_cli_test_partition": batch_cli_stats,
        "service_metrics_snapshot": metrics_snapshot,
    }
    (REPORTS_DIR / "benchmark_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    logger.info("Benchmark results: %s", json.dumps(results, indent=2))
    return results


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Benchmark FastAPI online latency & batch CLI throughput.")
    parser.add_argument("--requests", type=int, default=500, help="Number of timed /predict HTTP calls")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA_PATH)
    args = parser.parse_args(argv)
    run_benchmarks(n_requests=args.requests, data_path=args.data)
    return 0


if __name__ == "__main__":
    sys.exit(main())
