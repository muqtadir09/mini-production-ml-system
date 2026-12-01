# Mini Production ML System: Real-Time & Batch Financial Fraud Detection

An end-to-end production machine learning engineering system for **Credit Card Transaction Fraud Detection** (`Option B`), covering strict chronological leak-free data splitting, cost-sensitive imbalance handling, validation-driven threshold tuning, serialized artifact pipelines, a FastAPI REST microservice with Pydantic validation and degraded-mode fallback, a vectorized batch CLI scorer, empirical latency/throughput profiling, and PSI/KS drift monitoring.

---

## Repository Layout

```text
mini-production-ml-system/
├── README.md                          # Setup, reproducible run commands, curl & batch CLI examples
├── requirements.txt                   # Pinned Python dependencies
├── Dockerfile                         # Optional container build for FastAPI serving
├── data/
│   ├── fetch_data.py                  # Automated dataset download & integrity verification
│   └── sample_transactions.csv        # 200-row sample payload file for batch CLI testing
├── artifacts/
│   ├── fraud_model_pipeline.joblib    # Serialized champion preprocessing + model pipeline
│   ├── baseline_model.joblib          # Serialized class-weighted Logistic Regression baseline
│   ├── model_metadata.json            # Model version, tuned threshold, split stats & cost config
│   ├── drift_reference.json           # Training feature summary stats for drift checks
│   └── drift_reference_sample.csv.gz  # 5,000-row training reference sample for PSI/KS tests
├── src/
│   ├── features.py                    # Deterministic row-level feature engineering (zero leakage)
│   ├── data_pipeline.py               # Ingestion & strict chronological train/val/test splitting
│   ├── train.py                       # Baseline + ensemble training, threshold tuning, export
│   ├── evaluate.py                    # Held-out test evaluation, confusion matrix & PR/ROC plots
│   └── drift.py                       # Population Stability Index (PSI) & Kolmogorov-Smirnov tests
├── serving/
│   ├── schemas.py                     # Strict Pydantic v2 input/output schemas
│   ├── app.py                         # FastAPI service (/health, /predict, /predict/batch, /metrics)
│   ├── predict_batch.py               # Vectorized batch scoring CLI with record IDs
│   └── benchmark.py                   # Empirical API latency (p50/p95/p99) & batch throughput profiler
├── reports/                           # Evaluation summaries, drift CSVs, benchmark JSON & figures
└── tests/
    ├── test_schemas.py                # Schema validation & malformed payload rejection tests
    └── test_pipeline_and_inference.py # Leakage, API, fallback, outlier, NaN & drift tests
```

---

## Quickstart & Setup

### 1. Environment Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

> **macOS Note:** XGBoost and LightGBM require the OpenMP runtime (`brew install libomp`).

### 2. Fetch & Verify Dataset

Downloads the public ULB European Credit Card Fraud dataset (284,807 transactions, 0.1727% fraud) into `data/raw/creditcard.csv`:

```bash
python -m data.fetch_data
```

### 3. Train, Tune & Serialize Artifacts

Runs strict chronological splitting (70% Train / 15% Validation / 15% Test), trains the baselines (`DummyClassifier`, class-weighted `LogisticRegression`) and cost-sensitive tree ensembles (`RandomForest`, `XGBoost`, `LightGBM`), tunes the decision probability threshold strictly on Validation, and exports serialized pipelines to `artifacts/`:

```bash
python -m src.train
```

### 4. Evaluate on Held-Out Test Set & Run Drift Audit

Evaluates the frozen champion and baseline models on the unseen chronological Test partition, computes PSI/KS drift reports, and saves diagnostic plots under `reports/figures/`:

```bash
python -m src.evaluate
```

---

## Serving Interfaces

### Online Path: FastAPI REST Service

Start the live inference server:

```bash
uvicorn serving.app:app --host 127.0.0.1 --port 8000
```

**Health check:**

```bash
curl -s http://127.0.0.1:8000/health | python -m json.tool
```

**Single transaction prediction (`POST /predict`):**

```bash
curl -s -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "transaction_id": "TXN-DEMO-001",
    "Time": 155000.0,
    "Amount": 215.50,
    "V1": -1.35, "V2": 1.19, "V3": -1.78, "V4": 3.82,
    "V5": -0.42, "V6": -1.42, "V7": -2.53, "V8": 1.37,
    "V9": -2.77, "V10": -5.45, "V11": 3.92, "V12": -6.91,
    "V13": -0.99, "V14": -9.85, "V15": 1.46, "V16": -4.70,
    "V17": -8.21, "V18": 0.02, "V19": 0.40, "V20": 0.25,
    "V21": 0.51, "V22": 0.03, "V23": -0.11, "V24": 0.06,
    "V25": 0.12, "V26": -0.18, "V27": 0.23, "V28": -0.02
  }' | python -m json.tool
```

**Simulate degraded fallback mode:**

```bash
FRAUD_FORCE_DEGRADED=1 uvicorn serving.app:app --host 127.0.0.1 --port 8001
```

### Batch Path: Vectorized CLI Scorer

Score any CSV file containing `Time`, `V1`..`V28`, `Amount` (and optional `transaction_id`):

```bash
python -m serving.predict_batch \
  --input data/sample_transactions.csv \
  --output reports/sample_predictions.csv
```

---

## Benchmarking & Automated Tests

Run empirical HTTP latency (`p50`, `p95`, `p99`) and batch CLI throughput (`records/sec`) profiling:

```bash
python -m serving.benchmark --requests 500
```

Run unit and integration tests (schema validation, leakage safeguards, outliers, missing values, fallback mode, and PSI drift):

```bash
pytest -v
```

---

## Optional Docker Container

```bash
docker build -t fraud-ml-service .
docker run --rm -p 8000:8000 fraud-ml-service
```
