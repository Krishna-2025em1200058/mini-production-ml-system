"""
Batch Scoring CLI Module for Production Fraud Detection System.
Vectorized, high-throughput offline inference engine.
Accepts input CSV/JSON files, runs chunked vectorized scoring,
logs execution status, and writes output files with record IDs and audit trails.
"""

import os
import sys
import time
import json
import argparse
import logging
from datetime import datetime, timezone
import numpy as np
import pandas as pd
import joblib

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
if CURRENT_DIR not in sys.path:
    sys.path.insert(0, CURRENT_DIR)

from src.data_pipeline import ProductionPreprocessor, engineer_features

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("batch_scorer")

ARTIFACTS_DIR = os.path.join(CURRENT_DIR, "artifacts")


def load_scoring_pipeline():
    model_path = os.path.join(ARTIFACTS_DIR, "best_model.joblib")
    scaler_path = os.path.join(ARTIFACTS_DIR, "scaler.joblib")
    meta_path = os.path.join(ARTIFACTS_DIR, "model_metadata.json")
    
    if not (os.path.exists(model_path) and os.path.exists(scaler_path)):
        raise FileNotFoundError("Production model or preprocessor artifact not found. Run training first.")
        
    model = joblib.load(model_path)
    preprocessor = ProductionPreprocessor.load(scaler_path)
    
    threshold = 0.5
    if os.path.exists(meta_path):
        with open(meta_path, "r") as f:
            meta = json.load(f)
            threshold = float(meta.get("optimal_threshold", 0.5))
            
    return model, preprocessor, threshold


def run_batch_scoring(input_path: str, output_path: str, threshold: float = None, batch_size: int = 10000):
    t_start = time.perf_counter()
    logger.info(f"Initializing batch scoring workflow for input: {input_path}")
    
    model, preprocessor, default_threshold = load_scoring_pipeline()
    active_threshold = threshold if threshold is not None else default_threshold
    logger.info(f"Active Decision Threshold: {active_threshold:.4f}")
    
    # Read input file
    if input_path.endswith(".json"):
        df = pd.read_json(input_path)
    else:
        df = pd.read_csv(input_path)
        
    n_records = len(df)
    logger.info(f"Loaded {n_records:,} input records for batch scoring.")
    
    # Ensure record identifier exists
    if "transaction_id" in df.columns:
        record_ids = df["transaction_id"].astype(str).tolist()
    else:
        record_ids = [f"tx_rec_{i:07d}" for i in range(n_records)]
        
    probabilities = []
    total_chunks = int(np.ceil(n_records / batch_size))
    
    for chunk_idx in range(total_chunks):
        start_idx = chunk_idx * batch_size
        end_idx = min(start_idx + batch_size, n_records)
        chunk_df = df.iloc[start_idx:end_idx]
        
        # Transform and predict
        X_chunk = preprocessor.transform(chunk_df)
        chunk_probs = model.predict_proba(X_chunk)[:, 1]
        probabilities.extend(chunk_probs)
        logger.info(f"Scored chunk {chunk_idx + 1}/{total_chunks} ({end_idx:,}/{n_records:,} records)")
        
    probs = np.array(probabilities)
    predictions = (probs >= active_threshold).astype(int)
    
    # Determine risk tiers and actions
    risk_tiers = []
    actions = []
    for p, pred in zip(probs, predictions):
        if p >= 0.85:
            risk_tiers.append("CRITICAL")
            actions.append("BLOCK")
        elif pred == 1:
            risk_tiers.append("HIGH")
            actions.append("FLAG_FOR_REVIEW")
        elif p >= (active_threshold * 0.5):
            risk_tiers.append("MEDIUM")
            actions.append("MONITOR")
        else:
            risk_tiers.append("LOW")
            actions.append("APPROVE")
            
    timestamp_str = datetime.now(timezone.utc).isoformat()
    
    out_df = pd.DataFrame({
        "record_id": record_ids,
        "fraud_probability": np.round(probs, 4),
        "is_fraud": predictions,
        "decision_threshold": active_threshold,
        "risk_tier": risk_tiers,
        "recommended_action": actions,
        "scored_at": timestamp_str
    })
    
    # Write output
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    out_df.to_csv(output_path, index=False)
    
    total_elapsed = time.perf_counter() - t_start
    throughput = n_records / max(total_elapsed, 1e-6)
    fraud_count = int(predictions.sum())
    fraud_pct = (fraud_count / max(1, n_records)) * 100
    
    logger.info("=" * 60)
    logger.info("BATCH SCORING EXECUTION SUMMARY")
    logger.info("=" * 60)
    logger.info(f"Total Records Processed : {n_records:,}")
    logger.info(f"Frauds Identified       : {fraud_count:,} ({fraud_pct:.3f}%)")
    logger.info(f"Total Execution Time    : {total_elapsed:.2f} seconds")
    logger.info(f"Scoring Throughput      : {throughput:,.1f} records/second")
    logger.info(f"Output File Destination : {output_path}")
    logger.info("=" * 60)
    
    return {
        "total_records": n_records,
        "fraud_count": fraud_count,
        "fraud_pct": fraud_pct,
        "execution_time_seconds": total_elapsed,
        "throughput_records_per_second": throughput,
        "output_path": output_path
    }


def main():
    parser = argparse.ArgumentParser(description="Batch Scoring CLI for Production Fraud Model")
    parser.add_argument("--input", "-i", type=str, required=True, help="Path to input CSV or JSON file")
    parser.add_argument("--output", "-o", type=str, required=True, help="Path to output CSV destination")
    parser.add_argument("--threshold", "-t", type=float, default=None, help="Optional decision threshold override")
    parser.add_argument("--batch-size", "-b", type=int, default=10000, help="Batch chunk size for vectorized scoring")
    
    args = parser.parse_args()
    run_batch_scoring(args.input, args.output, args.threshold, args.batch_size)


if __name__ == "__main__":
    main()
