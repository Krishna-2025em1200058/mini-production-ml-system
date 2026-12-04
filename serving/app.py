"""
FastAPI REST Inference Microservice for Production Fraud Detection.
Implements:
  - GET /health: Health probe, model status, preprocessor verification, uptime
  - POST /predict: Single transaction scoring with Pydantic schema validation
  - POST /predict/batch: Vectorized batch scoring for multi-transaction requests
  - Graceful degradation & heuristic fallback on degradation/anomaly
  - Comprehensive latency and execution profiling headers
"""

import os
import sys
import time
import json
import logging
from contextlib import asynccontextmanager
from typing import Optional, List, Dict, Any

import numpy as np
import pandas as pd
import joblib
from fastapi import FastAPI, HTTPException, Request, status
from fastapi.responses import JSONResponse
from fastapi.exceptions import RequestValidationError
from fastapi.encoders import jsonable_encoder

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(CURRENT_DIR, ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.data_pipeline import ProductionPreprocessor, engineer_features, PCA_COLS
from serving.schemas import (
    TransactionInput,
    BatchTransactionInput,
    SinglePredictionResponse,
    BatchPredictionResponse,
    HealthResponse
)

# Logging configuration
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("fraud_api")

ARTIFACTS_DIR = os.path.join(PROJECT_ROOT, "artifacts")
START_TIME = time.time()

# In-memory model and preprocessor cache
app_state: Dict[str, Any] = {
    "model": None,
    "preprocessor": None,
    "metadata": {},
    "optimal_threshold": 0.5,
    "model_version": "1.0.0-lgbm-cost-sensitive"
}


def load_production_artifacts():
    if app_state["model"] is not None and app_state["preprocessor"] is not None:
        return
    best_model_path = os.path.join(ARTIFACTS_DIR, "best_model.joblib")
    scaler_path = os.path.join(ARTIFACTS_DIR, "scaler.joblib")
    metadata_path = os.path.join(ARTIFACTS_DIR, "model_metadata.json")
    
    if os.path.exists(best_model_path) and os.path.exists(scaler_path):
        logger.info("Loading serialized model and preprocessor artifacts...")
        app_state["model"] = joblib.load(best_model_path)
        app_state["preprocessor"] = ProductionPreprocessor.load(scaler_path)
    else:
        logger.warning("Artifacts not yet serialized. Inference will rely on heuristic fallback.")
        
    if os.path.exists(metadata_path):
        with open(metadata_path, "r") as f:
            meta = json.load(f)
            app_state["metadata"] = meta
            app_state["optimal_threshold"] = float(meta.get("optimal_threshold", 0.5))
            app_state["model_version"] = f"1.0.0-{meta.get('champion_model', 'production')}"


# Call eagerly on module import so artifacts are always immediately available
load_production_artifacts()


@asynccontextmanager
async def lifespan(app: FastAPI):
    load_production_artifacts()
    logger.info("Fraud Detection Service successfully initialized.")
    yield
    logger.info("Shutting down Fraud Detection Service.")


app = FastAPI(
    title="Financial Transaction Fraud Detection Microservice",
    description="High-throughput, low-latency REST API providing real-time scoring, Pydantic schema validation, and drift-resistant inference.",
    version="1.0.0",
    lifespan=lifespan
)


@app.exception_handler(RequestValidationError)
def validation_exception_handler(request: Request, exc: RequestValidationError):
    """
    Standardized rejection response for malformed or out-of-range payloads.
    """
    logger.warning(f"Payload validation failed for {request.url.path}: {exc.errors()}")
    return JSONResponse(
        status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
        content=jsonable_encoder({
            "error": "PayloadValidationError",
            "message": "The transaction payload failed schema validation.",
            "details": exc.errors()
        })
    )


def rule_based_heuristic_fallback(payload: Dict[str, Any]) -> float:
    """
    Fallback mechanism for degraded system state:
    Applies rule-based heuristic when primary model inference encounters an unrecoverable exception.
    """
    amount = float(payload.get("Amount", 0.0))
    # Extreme anomaly detection rules
    if amount > 5000.0:
        return 0.85
    # High negative PCA indicators for fraud (V14, V12, V10, V17)
    v14 = float(payload.get("V14", 0.0))
    v12 = float(payload.get("V12", 0.0))
    v10 = float(payload.get("V10", 0.0))
    v17 = float(payload.get("V17", 0.0))
    if v14 < -7.0 or v12 < -7.0 or v10 < -7.0 or v17 < -7.0:
        return 0.90
    return 0.0017  # Default empirical prior


@app.get("/", tags=["General"])
def root():
    return {
        "service": "Financial Transaction Fraud Detection API",
        "status": "active",
        "documentation": "/docs",
        "health_check": "/health",
        "prediction_endpoint": "/predict",
        "batch_prediction_endpoint": "/predict/batch"
    }


@app.get("/health", response_model=HealthResponse, tags=["Monitoring"])
def health_check():
    uptime = time.time() - START_TIME
    model_loaded = app_state["model"] is not None
    preprocessor_loaded = app_state["preprocessor"] is not None
    service_status = "healthy" if (model_loaded and preprocessor_loaded) else "degraded"
    
    return HealthResponse(
        status=service_status,
        model_loaded=model_loaded,
        preprocessor_loaded=preprocessor_loaded,
        champion_model=app_state.get("metadata", {}).get("champion_model", "Unavailable"),
        optimal_threshold=float(app_state["optimal_threshold"]),
        model_version=app_state["model_version"],
        uptime_seconds=round(uptime, 2)
    )


@app.post("/predict", response_model=SinglePredictionResponse, tags=["Inference"])
def predict_single(transaction: TransactionInput):
    t_start = time.perf_counter()
    tx_dict = transaction.model_dump()
    tx_id = tx_dict.get("transaction_id")
    
    model = app_state["model"]
    preprocessor = app_state["preprocessor"]
    threshold = app_state["optimal_threshold"]
    
    # Primary inference path
    if model is not None and preprocessor is not None:
        try:
            input_df = pd.DataFrame([tx_dict])
            X_proc = preprocessor.transform(input_df)
            prob = float(model.predict_proba(X_proc)[0, 1])
        except Exception as e:
            logger.error(f"Inference exception encountered: {e}. Executing fallback heuristic.", exc_info=True)
            prob = rule_based_heuristic_fallback(tx_dict)
    else:
        # Graceful fallback when model is unloaded
        prob = rule_based_heuristic_fallback(tx_dict)
        
    is_fraud = bool(prob >= threshold)
    
    # Determine risk tier and business action
    if prob >= 0.85:
        risk_tier = "CRITICAL"
        action = "BLOCK"
    elif is_fraud:
        risk_tier = "HIGH"
        action = "CHALLENGE_MFA"
    elif prob >= (threshold * 0.5):
        risk_tier = "MEDIUM"
        action = "MONITOR"
    else:
        risk_tier = "LOW"
        action = "APPROVE"
        
    latency_ms = (time.perf_counter() - t_start) * 1000.0
    
    return SinglePredictionResponse(
        transaction_id=tx_id,
        fraud_probability=round(prob, 4),
        is_fraud=is_fraud,
        decision_threshold=round(threshold, 4),
        risk_tier=risk_tier,
        action=action,
        inference_latency_ms=round(latency_ms, 3),
        model_version=app_state["model_version"]
    )


@app.post("/predict/batch", response_model=BatchPredictionResponse, tags=["Inference"])
def predict_batch(batch: BatchTransactionInput):
    t_start = time.perf_counter()
    records = [tx.model_dump() for tx in batch.transactions]
    batch_size = len(records)
    
    model = app_state["model"]
    preprocessor = app_state["preprocessor"]
    threshold = app_state["optimal_threshold"]
    
    probs = []
    if model is not None and preprocessor is not None:
        try:
            input_df = pd.DataFrame(records)
            X_proc = preprocessor.transform(input_df)
            probs = model.predict_proba(X_proc)[:, 1].tolist()
        except Exception as e:
            logger.error(f"Batch transformation error: {e}. Falling back to row heuristics.")
            probs = [rule_based_heuristic_fallback(r) for r in records]
    else:
        probs = [rule_based_heuristic_fallback(r) for r in records]
        
    predictions: List[SinglePredictionResponse] = []
    fraud_count = 0
    
    for r, prob in zip(records, probs):
        is_fraud = bool(prob >= threshold)
        if is_fraud:
            fraud_count += 1
            
        if prob >= 0.85:
            tier, action = "CRITICAL", "BLOCK"
        elif is_fraud:
            tier, action = "HIGH", "CHALLENGE_MFA"
        elif prob >= (threshold * 0.5):
            tier, action = "MEDIUM", "MONITOR"
        else:
            tier, action = "LOW", "APPROVE"
            
        predictions.append(
            SinglePredictionResponse(
                transaction_id=r.get("transaction_id"),
                fraud_probability=round(float(prob), 4),
                is_fraud=is_fraud,
                decision_threshold=round(threshold, 4),
                risk_tier=tier,
                action=action,
                inference_latency_ms=0.0,
                model_version=app_state["model_version"]
            )
        )
        
    total_latency_ms = (time.perf_counter() - t_start) * 1000.0
    avg_latency = total_latency_ms / max(1, batch_size)
    
    return BatchPredictionResponse(
        batch_size=batch_size,
        predictions=predictions,
        fraud_count=fraud_count,
        total_latency_ms=round(total_latency_ms, 3),
        avg_latency_per_record_ms=round(avg_latency, 3)
    )
