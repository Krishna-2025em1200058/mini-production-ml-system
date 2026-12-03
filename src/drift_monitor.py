"""
Operational Data Drift & Concept Drift Monitoring Engine.
Implements:
  - Population Stability Index (PSI) calculation for continuous numerical features
  - Kolmogorov-Smirnov (KS) two-sample non-parametric drift hypothesis testing
  - Production alerting thresholds and automated retraining triggers:
      * PSI < 0.10: Stable / Green (no action)
      * 0.10 <= PSI < 0.25: Moderate Shift / Yellow (flag audit alert)
      * PSI >= 0.25: Significant Drift / Red (trigger automated retraining)
  - Visual drift report generation
"""

import os
import sys
import json
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(CURRENT_DIR, ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.data_pipeline import PCA_COLS

ARTIFACTS_DIR = os.path.join(PROJECT_ROOT, "artifacts")


def calculate_psi(expected: np.ndarray, actual: np.ndarray, num_buckets: int = 10, epsilon: float = 1e-4) -> float:
    """
    Computes Population Stability Index (PSI) between baseline and production distributions.
    """
    # Remove NaN values
    expected = expected[~np.isnan(expected)]
    actual = actual[~np.isnan(actual)]
    
    if len(expected) == 0 or len(actual) == 0:
        return 0.0

    # Determine quantile bin edges from expected (baseline) distribution
    percentiles = np.linspace(0, 100, num_buckets + 1)
    bin_edges = np.percentile(expected, percentiles)
    bin_edges = np.unique(bin_edges)  # Handle identical percentiles
    
    if len(bin_edges) < 2:
        return 0.0

    # Ensure edge coverage
    bin_edges[0] = -np.inf
    bin_edges[-1] = np.inf

    # Calculate frequency distributions
    expected_counts, _ = np.histogram(expected, bins=bin_edges)
    actual_counts, _ = np.histogram(actual, bins=bin_edges)

    # Convert to proportions with smoothing epsilon
    expected_pct = expected_counts / len(expected)
    actual_pct = actual_counts / len(actual)

    expected_pct = np.where(expected_pct == 0, epsilon, expected_pct)
    actual_pct = np.where(actual_pct == 0, epsilon, actual_pct)

    # PSI formula: sum((Actual - Expected) * ln(Actual / Expected))
    psi_value = np.sum((actual_pct - expected_pct) * np.log(actual_pct / expected_pct))
    return float(psi_value)


def calculate_ks_test(expected: np.ndarray, actual: np.ndarray) -> dict:
    """
    Runs two-sample Kolmogorov-Smirnov test.
    """
    expected = expected[~np.isnan(expected)]
    actual = actual[~np.isnan(actual)]
    ks_stat, p_val = stats.ks_2samp(expected, actual)
    return {
        "ks_statistic": round(float(ks_stat), 4),
        "p_value": float(p_val),
        "drift_detected": bool(p_val < 0.01)
    }


def analyze_drift_across_partitions():
    train_path = os.path.join(ARTIFACTS_DIR, "train.csv")
    val_path = os.path.join(ARTIFACTS_DIR, "val.csv")
    test_path = os.path.join(ARTIFACTS_DIR, "test.csv")
    
    train_df = pd.read_csv(train_path)
    val_df = pd.read_csv(val_path)
    test_df = pd.read_csv(test_path)
    
    # Generate reproducible synthetic drifted production batch (e.g. Black Friday shock + adversarial fraud evasion)
    rng = np.random.default_rng(42)
    drifted_df = test_df.copy()
    drifted_df["Amount"] = drifted_df["Amount"] * rng.uniform(2.5, 4.0, size=len(drifted_df))
    drifted_df["V14"] = drifted_df["V14"] + rng.normal(-2.0, 1.2, size=len(drifted_df))
    drifted_df["V12"] = drifted_df["V12"] + rng.normal(-1.8, 1.0, size=len(drifted_df))
    
    # Monitor stationary predictive features (excluding monotonic elapsed Time)
    features_to_monitor = ["Amount", "V14", "V12", "V10", "V17", "V4"]
    
    scenarios = {
        "Validation Partition (Near-Term)": val_df,
        "Held-Out Test Partition (Future Window)": test_df,
        "Adversarial / Macro Shift Scenario (Simulated Drift)": drifted_df
    }
    
    audit_results = {}
    
    print("\n" + "=" * 80)
    print("OPERATIONAL DATA DRIFT AUDIT (PSI & KS-TEST)")
    print("=" * 80)
    
    for scenario_name, target_df in scenarios.items():
        feature_metrics = {}
        high_drift_count = 0
        moderate_drift_count = 0
        
        for feat in features_to_monitor:
            exp_vals = train_df[feat].values
            act_vals = target_df[feat].values
            
            psi = calculate_psi(exp_vals, act_vals)
            ks_res = calculate_ks_test(exp_vals, act_vals)
            
            if psi >= 0.25:
                status = "RED (Significant Drift)"
                high_drift_count += 1
            elif psi >= 0.10:
                status = "YELLOW (Moderate Shift)"
                moderate_drift_count += 1
            else:
                status = "GREEN (Stable)"
                
            feature_metrics[feat] = {
                "psi": round(psi, 4),
                "ks_stat": ks_res["ks_statistic"],
                "ks_pvalue": ks_res["p_value"],
                "ks_drift_flag": ks_res["drift_detected"],
                "drift_status": status
            }
            
        # Retraining decision policy
        if high_drift_count >= 1 or moderate_drift_count >= 3:
            policy_action = "TRIGGER_AUTOMATED_RETRAINING_PIPELINE"
            system_alert = "HIGH_ALERT"
        elif moderate_drift_count > 0:
            policy_action = "FLAG_FOR_ENGINEERING_REVIEW"
            system_alert = "MEDIUM_ALERT"
        else:
            policy_action = "NO_ACTION_REQUIRED"
            system_alert = "NORMAL"
            
        audit_results[scenario_name] = {
            "features": feature_metrics,
            "high_drift_feature_count": high_drift_count,
            "moderate_drift_feature_count": moderate_drift_count,
            "system_alert_level": system_alert,
            "recommended_action": policy_action
        }
        
        print(f"\nScenario: [{scenario_name}]")
        print(f"  System Alert: {system_alert} | Recommended Policy: {policy_action}")
        for f_name in ["Amount", "V14", "V12"]:
            f_dat = feature_metrics[f_name]
            print(f"    * {f_name:8s}: PSI = {f_dat['psi']:.4f} | KS-Stat = {f_dat['ks_stat']:.4f} | Status = {f_dat['drift_status']}")
            
    # Save drift results
    report_path = os.path.join(ARTIFACTS_DIR, "drift_analysis_report.json")
    with open(report_path, "w") as f:
        json.dump(audit_results, f, indent=2)
    print(f"\nSaved drift analysis report to: {report_path}")
    
    # Plot PSI comparison chart
    plot_df = []
    for sc_name, sc_data in audit_results.items():
        short_name = sc_name.split(" ")[0]
        for f_name, f_vals in sc_data["features"].items():
            plot_df.append({
                "Scenario": short_name,
                "Feature": f_name,
                "PSI": f_vals["psi"]
            })
            
    df_plot = pd.DataFrame(plot_df)
    fig, ax = plt.subplots(figsize=(10, 5), dpi=300)
    sns.barplot(data=df_plot, x="Feature", y="PSI", hue="Scenario", palette="Set2", ax=ax)
    ax.axhline(0.10, color="orange", linestyle="--", lw=1.5, label="Moderate Shift Threshold (0.10)")
    ax.axhline(0.25, color="red", linestyle="--", lw=1.5, label="Significant Drift Retraining Threshold (0.25)")
    ax.set_title("Population Stability Index (PSI) Across Production Scenarios", fontsize=13, fontweight="bold")
    ax.set_ylabel("Population Stability Index (PSI)", fontsize=11)
    ax.set_ylim([0, max(0.5, df_plot["PSI"].max() * 1.15)])
    ax.legend(frameon=True, loc="upper right")
    plt.tight_layout()
    
    plot_path = os.path.join(ARTIFACTS_DIR, "drift_psi_distribution.png")
    fig.savefig(plot_path)
    plt.close(fig)
    print(f"Saved drift visualization to: {plot_path}")


if __name__ == "__main__":
    analyze_drift_across_partitions()
