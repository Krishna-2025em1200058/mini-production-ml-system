"""
Automated Unit Test Suite for Production Fraud Detection System.
Tests:
  - Pydantic schema validation & malformed payload rejection
  - REST service inference functions (/health, /predict, /predict/batch)
  - Edge-case robustness: extreme numeric outliers, zero amounts, boundary constraints
  - Graceful degradation and rule-based heuristic fallback under failure
  - Data pipeline cyclical time boundary conditions and leak-free transformations
"""

import os
import sys
import pytest
import numpy as np
import pandas as pd
from pydantic import ValidationError

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(CURRENT_DIR, ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from serving.app import (
    app_state,
    predict_single,
    predict_batch,
    health_check,
    root,
    rule_based_heuristic_fallback
)
from serving.schemas import (
    TransactionInput,
    BatchTransactionInput,
    SinglePredictionResponse,
    BatchPredictionResponse,
    HealthResponse
)
from src.data_pipeline import ProductionPreprocessor, engineer_features

VALID_PAYLOAD = {
    "transaction_id": "test_tx_001",
    "Time": 406.0,
    "Amount": 149.62,
    "V1": -1.3598, "V2": -0.0727, "V3": 2.5363, "V4": 1.3781,
    "V5": -0.3383, "V6": 0.4623, "V7": 0.2395, "V8": 0.0986,
    "V9": 0.3637, "V10": 0.0907, "V11": -0.5515, "V12": -0.6178,
    "V13": -0.9913, "V14": -0.3111, "V15": 1.4681, "V16": -0.4704,
    "V17": 0.2079, "V18": 0.0257, "V19": 0.4039, "V20": 0.2514,
    "V21": -0.0183, "V22": 0.2778, "V23": -0.1104, "V24": 0.0669,
    "V25": 0.1285, "V26": -0.1891, "V27": 0.1335, "V28": -0.0210
}


# ==============================================================================
# 1. Pydantic Schema Validation & Rejection Tests
# ==============================================================================

def test_valid_payload_pydantic_schema():
    tx = TransactionInput(**VALID_PAYLOAD)
    assert tx.transaction_id == "test_tx_001"
    assert tx.Amount == 149.62
    assert tx.Time == 406.0


def test_missing_required_amount_rejected():
    payload = VALID_PAYLOAD.copy()
    del payload["Amount"]
    with pytest.raises(ValidationError):
        TransactionInput(**payload)


def test_negative_amount_rejected():
    payload = VALID_PAYLOAD.copy()
    payload["Amount"] = -50.00
    with pytest.raises(ValidationError):
        TransactionInput(**payload)


def test_extreme_amount_ceiling_rejected():
    payload = VALID_PAYLOAD.copy()
    payload["Amount"] = 2_500_000.0
    with pytest.raises(ValidationError):
        TransactionInput(**payload)


def test_malformed_string_in_numeric_pca_rejected():
    payload = VALID_PAYLOAD.copy()
    payload["V1"] = "invalid_string_component"
    with pytest.raises(ValidationError):
        TransactionInput(**payload)


# ==============================================================================
# 2. Endpoints & Inference Integrity Tests
# ==============================================================================

def test_health_check_endpoint():
    res = health_check()
    assert isinstance(res, HealthResponse)
    assert res.status in ["healthy", "degraded"]
    assert res.model_loaded is True
    assert res.preprocessor_loaded is True
    assert res.optimal_threshold > 0.0
    assert res.uptime_seconds >= 0.0


def test_root_endpoint():
    res = root()
    assert res["status"] == "active"
    assert "prediction_endpoint" in res


def test_predict_single_endpoint():
    tx = TransactionInput(**VALID_PAYLOAD)
    res = predict_single(tx)
    assert isinstance(res, SinglePredictionResponse)
    assert res.transaction_id == "test_tx_001"
    assert 0.0 <= res.fraud_probability <= 1.0
    assert isinstance(res.is_fraud, bool)
    assert res.action in ["APPROVE", "MONITOR", "CHALLENGE_MFA", "BLOCK"]
    assert res.risk_tier in ["LOW", "MEDIUM", "HIGH", "CRITICAL"]
    assert res.inference_latency_ms >= 0.0


def test_predict_batch_endpoint():
    tx1 = TransactionInput(**VALID_PAYLOAD)
    tx2 = TransactionInput(**VALID_PAYLOAD)
    batch_input = BatchTransactionInput(transactions=[tx1, tx2])
    res = predict_batch(batch_input)
    assert isinstance(res, BatchPredictionResponse)
    assert res.batch_size == 2
    assert len(res.predictions) == 2
    assert res.total_latency_ms >= 0.0


# ==============================================================================
# 3. Robustness & Edge-Case Handling Tests
# ==============================================================================

def test_zero_amount_transaction():
    payload = VALID_PAYLOAD.copy()
    payload["Amount"] = 0.0
    tx = TransactionInput(**payload)
    res = predict_single(tx)
    assert 0.0 <= res.fraud_probability <= 1.0


def test_extreme_numeric_outlier():
    payload = VALID_PAYLOAD.copy()
    payload["V1"] = 999.0
    payload["V2"] = -999.0
    payload["Amount"] = 999_999.0
    tx = TransactionInput(**payload)
    res = predict_single(tx)
    assert 0.0 <= res.fraud_probability <= 1.0


def test_cyclical_time_bounds():
    df = pd.DataFrame({
        "Time": [0.0, 3600.0, 43200.0, 86400.0, 172800.0],
        "Amount": [10.0, 50.0, 100.0, 500.0, 1000.0]
    })
    for i in range(1, 29):
        df[f"V{i}"] = 0.0
    eng = engineer_features(df)
    assert np.all(eng["sin_hour"] >= -1.0) and np.all(eng["sin_hour"] <= 1.0)
    assert np.all(eng["cos_hour"] >= -1.0) and np.all(eng["cos_hour"] <= 1.0)
    assert np.all(eng["log_amount"] >= 0.0)


# ==============================================================================
# 4. Graceful Degradation & Heuristic Fallback Tests
# ==============================================================================

def test_heuristic_fallback_severe_anomaly():
    severe_anomaly = {
        "Amount": 12000.0,
        "V14": -14.0,
        "V12": -9.0,
        "V10": -8.0,
        "V17": -10.0
    }
    prob = rule_based_heuristic_fallback(severe_anomaly)
    assert prob >= 0.85


def test_heuristic_fallback_normal_prior():
    normal_payload = {
        "Amount": 35.0,
        "V14": 0.2, "V12": -0.1, "V10": 0.05, "V17": -0.02
    }
    prob = rule_based_heuristic_fallback(normal_payload)
    assert prob == pytest.approx(0.0017, rel=1e-2)


def test_graceful_fallback_when_model_unloaded():
    original_model = app_state["model"]
    try:
        app_state["model"] = None
        tx = TransactionInput(**VALID_PAYLOAD)
        res = predict_single(tx)
        assert isinstance(res, SinglePredictionResponse)
        assert 0.0 <= res.fraud_probability <= 1.0
    finally:
        app_state["model"] = original_model
