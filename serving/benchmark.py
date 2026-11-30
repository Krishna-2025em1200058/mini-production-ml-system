"""
Empirical Latency & Throughput Profiling Suite.
Measures:
  - Online API request latency percentiles: p50, p95, p99 over repeated requests
  - Vectorized batch throughput across varying batch sizes (10 to 1,000)
  - Batch CLI throughput (records per second)
  - Distribution plotting and serialization to artifacts/
"""

import os
import sys
import time
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(CURRENT_DIR, ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from serving.app import predict_single, predict_batch, health_check
from serving.schemas import TransactionInput, BatchTransactionInput
from predict_batch import run_batch_scoring

ARTIFACTS_DIR = os.path.join(PROJECT_ROOT, "artifacts")


def run_latency_and_throughput_benchmarks(n_single_requests: int = 500):
    print("\n" + "=" * 80)
    print("EMPIRICAL LATENCY & THROUGHPUT PROFILING")
    print("=" * 80)
    
    sample_payload = {
        "transaction_id": "bench_tx_001",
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
    
    # 1. Warm-up
    print("Warming up inference pipeline...")
    for _ in range(25):
        tx = TransactionInput(**sample_payload)
        predict_single(tx)
        
    # 2. Benchmark Single Transaction Latencies
    print(f"Executing {n_single_requests:,} repeated single-transaction requests through schema & inference pipeline...")
    latencies_ms = []
    
    for _ in range(n_single_requests):
        t0 = time.perf_counter()
        tx = TransactionInput(**sample_payload)
        resp = predict_single(tx)
        t_elapsed = (time.perf_counter() - t0) * 1000.0
        latencies_ms.append(t_elapsed)
        
    latencies = np.array(latencies_ms)
    p50 = float(np.percentile(latencies, 50))
    p90 = float(np.percentile(latencies, 90))
    p95 = float(np.percentile(latencies, 95))
    p99 = float(np.percentile(latencies, 99))
    mean_lat = float(np.mean(latencies))
    min_lat = float(np.min(latencies))
    max_lat = float(np.max(latencies))
    std_lat = float(np.std(latencies))
    rps = float(n_single_requests / (np.sum(latencies) / 1000.0))
    
    print("\n--- Online Single Prediction Latency Profile (/predict) ---")
    print(f"  Sample Count    : {n_single_requests:,}")
    print(f"  p50 (Median)    : {p50:.2f} ms")
    print(f"  p90 Latency     : {p90:.2f} ms")
    print(f"  p95 Latency     : {p95:.2f} ms")
    print(f"  p99 Latency     : {p99:.2f} ms")
    print(f"  Mean Latency    : {mean_lat:.2f} ms (+/- {std_lat:.2f} ms)")
    print(f"  Min / Max       : {min_lat:.2f} ms / {max_lat:.2f} ms")
    print(f"  Throughput (RPS): {rps:.1f} req/sec")
    
    # 3. Benchmark Vectorized Batch Endpoint (/predict/batch)
    batch_sizes = [10, 50, 100, 500, 1000]
    batch_benchmarks = {}
    print("\n--- Batch REST Endpoint Throughput Profile (/predict/batch) ---")
    
    for b_size in batch_sizes:
        tx_list = [TransactionInput(**sample_payload) for _ in range(b_size)]
        batch_input = BatchTransactionInput(transactions=tx_list)
        
        trial_latencies = []
        for _ in range(5):
            t0 = time.perf_counter()
            resp = predict_batch(batch_input)
            trial_latencies.append((time.perf_counter() - t0) * 1000.0)
            
        mean_b_lat = float(np.mean(trial_latencies))
        rec_per_sec = float(b_size / (mean_b_lat / 1000.0))
        batch_benchmarks[f"batch_{b_size}"] = {
            "batch_size": b_size,
            "mean_latency_ms": round(mean_b_lat, 2),
            "records_per_second": round(rec_per_sec, 1)
        }
        print(f"  Batch Size {b_size:4d}: {mean_b_lat:6.2f} ms total | {rec_per_sec:8,.1f} records/sec")
        
    # 4. Benchmark Offline CLI Batch Scoring
    test_csv = os.path.join(ARTIFACTS_DIR, "test.csv")
    bench_out = os.path.join(ARTIFACTS_DIR, "benchmark_scored.csv")
    cli_result = run_batch_scoring(test_csv, bench_out, batch_size=10000)
    
    benchmark_report = {
        "online_single_predict": {
            "num_requests": n_single_requests,
            "p50_ms": round(p50, 3),
            "p90_ms": round(p90, 3),
            "p95_ms": round(p95, 3),
            "p99_ms": round(p99, 3),
            "mean_ms": round(mean_lat, 3),
            "std_ms": round(std_lat, 3),
            "min_ms": round(min_lat, 3),
            "max_ms": round(max_lat, 3),
            "throughput_rps": round(rps, 1)
        },
        "online_batch_predict": batch_benchmarks,
        "offline_batch_cli": {
            "total_records": cli_result["total_records"],
            "throughput_records_per_sec": round(cli_result["throughput_records_per_second"], 1),
            "execution_time_seconds": round(cli_result["execution_time_seconds"], 3)
        }
    }
    
    # Save benchmark results
    bench_path = os.path.join(ARTIFACTS_DIR, "benchmark_results.json")
    with open(bench_path, "w") as f:
        json.dump(benchmark_report, f, indent=2)
    print(f"\nSaved empirical benchmark report to: {bench_path}")
    
    # 5. Plot Latency Distribution
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5), dpi=300)
    
    # Histogram & Percentiles
    sns.histplot(latencies, bins=30, kde=True, color="#1f77b4", ax=ax1)
    ax1.axvline(p50, color="green", linestyle="--", lw=2, label=f"p50: {p50:.2f} ms")
    ax1.axvline(p95, color="orange", linestyle="--", lw=2, label=f"p95: {p95:.2f} ms")
    ax1.axvline(p99, color="red", linestyle="--", lw=2, label=f"p99: {p99:.2f} ms")
    ax1.set_title(f"REST Service Latency Profile ({n_single_requests:,} Invocations)", fontsize=12, fontweight="bold")
    ax1.set_xlabel("Latency (ms)", fontsize=11)
    ax1.set_ylabel("Request Frequency", fontsize=11)
    ax1.legend(frameon=True)
    
    # Batch Scaling Curve
    b_sizes = [v["batch_size"] for v in batch_benchmarks.values()]
    b_throughputs = [v["records_per_second"] for v in batch_benchmarks.values()]
    ax2.plot(b_sizes, b_throughputs, marker="o", color="#2ca02c", lw=2.5, markersize=8)
    ax2.set_title("Vectorized Batch Inference Throughput Scaling", fontsize=12, fontweight="bold")
    ax2.set_xlabel("Batch Payload Size (Records)", fontsize=11)
    ax2.set_ylabel("Throughput (Records / Second)", fontsize=11)
    ax2.grid(True, linestyle=":", alpha=0.6)
    
    plt.tight_layout()
    plot_path = os.path.join(ARTIFACTS_DIR, "latency_profile.png")
    fig.savefig(plot_path)
    plt.close(fig)
    print(f"Saved latency profile visualization to: {plot_path}")


if __name__ == "__main__":
    run_latency_and_throughput_benchmarks()
