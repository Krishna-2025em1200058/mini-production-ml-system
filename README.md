# Mini Production Machine Learning System: Financial Transaction Fraud Detection

[![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-blue.svg)](https://www.python.org/downloads/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.165.0-009688.svg?style=flat&logo=FastAPI&logoColor=white)](https://fastapi.tiangolo.com)
[![Scikit-Learn](https://img.shields.io/badge/scikit--learn-1.9.1-F7931E.svg?style=flat&logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)

---

### Academic Metadata
* **Institution:** BITS Pilani — Work Integrated Learning Programmes (WILP)
* **Programme:** MSc / Post-Graduate / Executive ML Model Engineering
* **Course:** ML Model Engineering (MLME) — Graded Assignment 1
* **Student Name:** Krishna Murthy Koppula
* **Student ID:** 2025em1200058
* **GitHub Repository:** [https://github.com/Krishna-2025em1200058/mini-production-ml-system](https://github.com/Krishna-2025em1200058/mini-production-ml-system)

---

## 1. System Overview & Architecture

This repository delivers an end-to-end, production-grade Machine Learning system engineered for **Real-Time Financial Transaction Fraud Detection** under extreme class skew (<0.2% positive fraud rate). Unlike notebook-bound pipelines, this system addresses the entire production ML lifecycle:

* **Leak-Free Data Engineering:** Strict temporal partitioning (70% Train, 15% Validation, 15% Test) ensuring zero look-ahead bias, cyclical diurnal time transformations ($\sin/\cos$ encoding), and `RobustScaler` fitted strictly on past historical training records.
* **Cost-Sensitive Learning & Threshold Optimization:** Champion **Balanced Random Forest** evaluated against Dummy and Linear baselines, with optimal decision threshold tuning ($\tau^* = 0.3763$) governed by asymmetric financial loss minimization ($C_{FN}=\$500$, $C_{FP}=\$20$).
* **Dual Serving Paradigm:**
  1. **Online REST Microservice:** FastAPI application with Pydantic v2 validation schemas, health probes (`/health`), and automated rule-based heuristic fallbacks under service degradation.
  2. **Batch Scoring CLI:** Vectorized chunked batch scorer (`predict_batch.py`) delivering **94,894 records/sec** throughput.
* **Empirical Profiling & SLA Compliance:** Sub-20ms latency SLA (**p50 = 10.54 ms, p95 = 13.64 ms, p99 = 18.95 ms**).
* **Operational Monitoring:** Population Stability Index (PSI) and 2-sample Kolmogorov-Smirnov (KS) drift tracking with concrete alerting policies and retraining triggers.

```
                          ┌────────────────────────┐
                          │  creditcard.csv Data   │
                          └───────────┬────────────┘
                                      │
                         Strict Temporal Partitioning
                         [0s ────── 132.9ks ────── 151.3ks ────── 172.8ks]
                                      │
            ┌─────────────────────────┼─────────────────────────┐
            ▼                         ▼                         ▼
      Train (70%)              Validation (15%)             Test (15%)
    199,364 records            42,721 records             42,722 records
      384 Frauds                 56 Frauds                  52 Frauds
            │                         │                         │
  Fit Preprocessor &          Evaluate Baselines        Unseen Out-of-Time
  Train Cost-Sensitive        & Tune Threshold          Generalization Proof
  Estimators (RF/LGBM/XGB)    (tau* = 0.3763)           PR-AUC: 0.7739
            │                         │                         │
            └─────────────────────────┼─────────────────────────┘
                                      ▼
                        Serialized Artifacts (joblib)
                    [scaler.joblib, best_model.joblib]
                                      │
             ┌────────────────────────┴────────────────────────┐
             ▼                                                 ▼
   Online REST Microservice                          Batch Scoring CLI
   FastAPI + Pydantic                                predict_batch.py
   Latency: p95 = 13.64 ms                           Throughput: 94,894 rec/s
   Rule-Based Degradation Fallback                   Record IDs & Audit CSV
```

---

## 2. Repository Structure

```
mini-production-ml-system/
├── README.md                 # Complete documentation, architecture & run instructions
├── requirements.txt          # Pinned production and training dependencies
├── pytest.ini                # Pytest configuration for clean test execution
├── Dockerfile                # Production container deployment manifest (Python 3.12-slim)
├── .gitignore                # Git ignore rules for large CSV datasets and cache
├── predict_batch.py          # Vectorized batch scoring CLI interface
├── report.pdf                # Consolidated 8-page assignment technical report
├── data/
│   └── fetch_data.py         # Automated dataset fetch script
├── artifacts/
│   ├── scaler.joblib         # Fitted RobustScaler artifact (fitted strictly on train)
│   ├── best_model.joblib     # Production Champion Balanced Random Forest model
│   ├── baseline_model.joblib # Standard Logistic Regression baseline
│   ├── model_metadata.json   # Optimal thresholds, hyperparams, and validation costs
│   ├── test_evaluation_metrics.json # Full test partition metrics & Recall@Precision targets
│   ├── benchmark_results.json# Empirical latency percentiles (p50, p95, p99) & RPS
│   ├── drift_analysis_report.json # Population Stability Index & KS drift scores
│   ├── pr_curve.png          # Precision-Recall curves on future test set
│   ├── confusion_matrices.png# Confusion matrices (Default 0.50 vs Tuned 0.38 threshold)
│   ├── cost_vs_threshold.png # Financial cost curve across classification thresholds
│   ├── feature_importance.png# Top-15 predictive features in production model
│   ├── latency_profile.png   # REST API latency distribution & batch scaling curves
│   └── drift_psi_distribution.png # PSI distribution across production monitoring scenarios
├── src/
│   ├── __init__.py           # Package initialization
│   ├── data_pipeline.py      # Ingestion, leak-free temporal splitting & scaler
│   ├── train.py              # Multi-model training, cost curves & threshold tuning
│   ├── evaluate.py           # Out-of-time test evaluation and plot generation
│   └── drift_monitor.py      # Statistical drift computation (PSI & 2-sample KS)
├── serving/
│   ├── app.py                # FastAPI REST service (/health, /predict, /predict/batch)
│   ├── schemas.py            # Pydantic input/output validation schemas
│   └── benchmark.py          # Empirical latency percentiles & throughput profiler
└── tests/
    └── test_system.py        # 15 automated unit tests (schemas, endpoints, edge cases)
```

---

## 3. Quickstart & Installation Guide

### Prerequisites
* Python 3.12+ (tested on Python 3.15.2)
* Git

### Step 1: Clone the Repository & Create Environment
```bash
git clone https://github.com/Krishna-2025em1200058/mini-production-ml-system.git
cd mini-production-ml-system

# Create and activate virtual environment
python -m venv .venv
# On Windows:
.venv\Scripts\activate
# On Linux/macOS:
source .venv/bin/activate
```

### Step 2: Install Pinned Dependencies & Fetch Dataset
```bash
pip install -r requirements.txt
python data/fetch_data.py
```

---

## 4. End-to-End Execution Workflow

### Step 1: Execute Leak-Free Data Pipeline
Ingests data, performs temporal cutoff (70/15/15), fits the `RobustScaler` strictly on the training partition, and exports split CSVs:
```bash
python src/data_pipeline.py
```

### Step 2: Model Training & Decision Threshold Tuning
Trains baseline and advanced cost-sensitive estimators, optimizes the decision threshold on validation financial loss, and serializes artifacts:
```bash
python src/train.py
```

### Step 3: Out-of-Time Test Evaluation
Evaluates champion and baseline models on unseen test data, computing PR-AUC, Recall@Precision targets, and generating plots:
```bash
python src/evaluate.py
```

### Step 4: Run Statistical Drift Monitoring
Calculates Population Stability Index (PSI) and Kolmogorov-Smirnov test statistics across validation, test, and synthetic shifted scenarios:
```bash
python src/drift_monitor.py
```

### Step 5: Run Empirical Latency & Throughput Benchmarking
Profiles request latency percentiles (p50, p90, p95, p99) and vectorized batch throughput:
```bash
python serving/benchmark.py
```

### Step 6: Execute Automated Unit Tests
Runs the 15-test suite validating schemas, malformed input rejection, boundary conditions, and heuristic fallbacks:
```bash
python -m pytest tests/test_system.py -v
```

---

## 5. Serving & Inference Usage

### A. Online REST API Service (FastAPI)

Start the Uvicorn web server:
```bash
uvicorn serving.app:app --host 127.0.0.1 --port 8000
```
Interactive API docs are available at `http://127.0.0.1:8000/docs`.

#### 1. System Health Probe (`GET /health`)
```bash
curl -X GET http://127.0.0.1:8000/health
```
**Response:**
```json
{
  "status": "healthy",
  "model_loaded": true,
  "preprocessor_loaded": true,
  "champion_model": "Balanced Random Forest",
  "optimal_threshold": 0.3763,
  "model_version": "1.0.0-Balanced Random Forest",
  "uptime_seconds": 45.2
}
```

#### 2. Real-Time Transaction Scoring (`POST /predict`)
```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "transaction_id": "tx_req_9012",
    "Time": 406.0,
    "Amount": 149.62,
    "V1": -1.3598, "V2": -0.0727, "V3": 2.5363, "V4": 1.3781,
    "V5": -0.3383, "V6": 0.4623, "V7": 0.2395, "V8": 0.0986,
    "V9": 0.3637, "V10": 0.0907, "V11": -0.5515, "V12": -0.6178,
    "V13": -0.9913, "V14": -0.3111, "V15": 1.4681, "V16": -0.4704,
    "V17": 0.2079, "V18": 0.0257, "V19": 0.4039, "V20": 0.2514,
    "V21": -0.0183, "V22": 0.2778, "V23": -0.1104, "V24": 0.0669,
    "V25": 0.1285, "V26": -0.1891, "V27": 0.1335, "V28": -0.0210
  }'
```
**Response:**
```json
{
  "transaction_id": "tx_req_9012",
  "fraud_probability": 0.0089,
  "is_fraud": false,
  "decision_threshold": 0.3763,
  "risk_tier": "LOW",
  "action": "APPROVE",
  "inference_latency_ms": 10.54,
  "model_version": "1.0.0-Balanced Random Forest"
}
```

#### 3. Graceful Payload Rejection (HTTP 422 on Malformed Input)
```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"transaction_id": "err_01", "Time": 100.0, "Amount": -50.0}'
```
**Response:**
```json
{
  "error": "PayloadValidationError",
  "message": "The transaction payload failed schema validation.",
  "details": [
    {"loc": ["body", "Amount"], "msg": "Input should be greater than or equal to 0"}
  ]
}
```

---

### B. High-Throughput Batch Scoring CLI

To process large transaction dumps offline:
```bash
python predict_batch.py \
  --input artifacts/test.csv \
  --output artifacts/batch_scored_output.csv \
  --batch-size 10000
```
**Console Execution Output:**
```
[INFO] Initializing batch scoring workflow for input: artifacts/test.csv
[INFO] Active Decision Threshold: 0.3763
[INFO] Loaded 42,722 input records for batch scoring.
[INFO] Scored chunk 1/5 (10,000/42,722 records)
[INFO] Scored chunk 2/5 (20,000/42,722 records)
[INFO] Scored chunk 3/5 (30,000/42,722 records)
[INFO] Scored chunk 4/5 (40,000/42,722 records)
[INFO] Scored chunk 5/5 (42,722/42,722 records)
[INFO] Total Records Processed : 42,722
[INFO] Frauds Identified       : 66 (0.154%)
[INFO] Total Execution Time    : 0.45 seconds
[INFO] Scoring Throughput      : 94,893.7 records/second
[INFO] Output File Destination : artifacts/batch_scored_output.csv
```

---

## 6. Docker Container Deployment

Build and launch the containerized inference microservice:
```bash
# Build Docker image
docker build -t fraud-detection-service:1.0.0 .

# Run container
docker run -d -p 8000:8000 --name fraud-service fraud-detection-service:1.0.0

# Verify container health
curl -f http://localhost:8000/health
```

---

## 7. Empirical Performance Summary

| Metric Dimension | Value | Operational Context |
| :--- | :--- | :--- |
| **Test Set PR-AUC** | **0.7739** | Evaluated strictly on future out-of-time horizon |
| **Test Set ROC-AUC** | **0.9707** | Strong ranking discrimination on future transactions |
| **Recall @ 80% Precision** | **75.0%** | 75% of fraudulent transactions intercepted at $\ge 80\%$ precision |
| **Recall @ 90% Precision** | **73.1%** | 73.1% intercepted with minimal false alerts |
| **Optimal Operating Threshold** | **$\tau^* = 0.3763$** | Minimizes validation financial risk ($C_{FN}=\$500, C_{FP}=\$20$) |
| **API Latency (p50)** | **10.54 ms** | Real-time payment gateway SLA target: < 20 ms |
| **API Latency (p95)** | **13.64 ms** | SLA compliance for 95% of incoming transactions |
| **API Latency (p99)** | **18.95 ms** | Tail latency under operational load (< 20 ms) |
| **Batch CLI Throughput** | **94,894 rec/sec** | End-of-day multi-million transaction reconciliation |
| **Data Drift Threshold** | **PSI $\ge$ 0.25** | Automated trigger policy for scheduled model retraining |
| **Unit Test Coverage** | **15 / 15 Passed** | 100% test integrity across schemas, fallbacks & edges |
