"""
Model Evaluation & Production Validation Module.
Evaluates champion and baseline models on the strictly held-out Test partition (temporal split).
Generates:
  - Precision-Recall curves & ROC curves
  - Confusion matrices (default vs. cost-optimized threshold)
  - Recall@Precision (e.g., at 80% and 90% precision targets)
  - Financial utility & loss curves
  - Publication-ready evaluation plots saved to artifacts/
"""

import os
import sys
import json
import numpy as np
import pandas as pd
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(CURRENT_DIR, ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.data_pipeline import ProductionPreprocessor, engineer_features

from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
    precision_recall_curve,
    roc_curve,
    confusion_matrix,
    f1_score
)

ARTIFACTS_DIR = os.path.join(PROJECT_ROOT, "artifacts")


def evaluate_on_test():
    test_path = os.path.join(ARTIFACTS_DIR, "test.csv")
    best_model_path = os.path.join(ARTIFACTS_DIR, "best_model.joblib")
    baseline_model_path = os.path.join(ARTIFACTS_DIR, "baseline_model.joblib")
    metadata_path = os.path.join(ARTIFACTS_DIR, "model_metadata.json")
    
    preprocessor = ProductionPreprocessor.load()
    best_model = joblib.load(best_model_path)
    baseline_model = joblib.load(baseline_model_path)
    with open(metadata_path, "r") as f:
        metadata = json.load(f)
        
    test_df = pd.read_csv(test_path)
    feature_cols = [c for c in test_df.columns if c != "Class"]
    y_test = test_df["Class"].values.astype(int)
    
    print(f"Transforming Test partition ({len(test_df):,} samples, {y_test.sum()} frauds)...")
    X_test_proc = preprocessor.transform(test_df[feature_cols])
    
    probs_champion = best_model.predict_proba(X_test_proc)[:, 1]
    probs_baseline = baseline_model.predict_proba(X_test_proc)[:, 1]
    
    opt_threshold = float(metadata.get("optimal_threshold", 0.5))
    cost_fn = float(metadata.get("cost_fn_dollars", 500.0))
    cost_fp = float(metadata.get("cost_fp_dollars", 20.0))
    
    preds_champ_default = (probs_champion >= 0.5).astype(int)
    preds_champ_opt = (probs_champion >= opt_threshold).astype(int)
    preds_base_default = (probs_baseline >= 0.5).astype(int)
    
    def get_metrics_dict(y_true, y_probs, y_pred, name, thresh):
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
        loss = (fn * cost_fn) + (fp * cost_fp)
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        pr_auc = float(average_precision_score(y_true, y_probs))
        roc_auc = float(roc_auc_score(y_true, y_probs))
        f1_pos = float(f1_score(y_true, y_pred, pos_label=1, zero_division=0))
        f1_mac = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
        
        return {
            "model_name": name,
            "threshold": round(thresh, 4),
            "pr_auc": round(pr_auc, 4),
            "roc_auc": round(roc_auc, 4),
            "f1_positive": round(f1_pos, 4),
            "f1_macro": round(f1_mac, 4),
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "financial_loss_dollars": round(loss, 2),
            "confusion_matrix": {"tp": int(tp), "fp": int(fp), "tn": int(tn), "fn": int(fn)}
        }
        
    champ_default_metrics = get_metrics_dict(y_test, probs_champion, preds_champ_default, "Champion (Default Threshold)", 0.5)
    champ_opt_metrics = get_metrics_dict(y_test, probs_champion, preds_champ_opt, "Champion (Tuned Threshold)", opt_threshold)
    base_metrics = get_metrics_dict(y_test, probs_baseline, preds_base_default, "Standard Logistic Regression Baseline", 0.5)
    
    def recall_at_precision(y_true, y_probs, target_prec):
        p_c, r_c, _ = precision_recall_curve(y_true, y_probs)
        return max([float(r) for p, r in zip(p_c, r_c) if p >= target_prec], default=0.0)

    # Recall@Precision targets for both baseline and champion
    p_curve, r_curve, th_curve = precision_recall_curve(y_test, probs_champion)
    recall_at_80p = recall_at_precision(y_test, probs_champion, 0.80)
    recall_at_90p = recall_at_precision(y_test, probs_champion, 0.90)

    base_metrics["recall_at_80_precision"] = round(recall_at_precision(y_test, probs_baseline, 0.80), 4)
    base_metrics["recall_at_90_precision"] = round(recall_at_precision(y_test, probs_baseline, 0.90), 4)
    champ_default_metrics["recall_at_80_precision"] = round(recall_at_80p, 4)
    champ_default_metrics["recall_at_90_precision"] = round(recall_at_90p, 4)
    champ_opt_metrics["recall_at_80_precision"] = round(recall_at_80p, 4)
    champ_opt_metrics["recall_at_90_precision"] = round(recall_at_90p, 4)
    
    test_results = {
        "baseline_logistic_regression": base_metrics,
        "champion_default_threshold": champ_default_metrics,
        "champion_cost_optimized_threshold": champ_opt_metrics
    }
    
    with open(os.path.join(ARTIFACTS_DIR, "test_evaluation_metrics.json"), "w") as f:
        json.dump(test_results, f, indent=2)
        
    print("\n" + "=" * 70)
    print("HELD-OUT TEST PARTITION EVALUATION RESULTS")
    print("=" * 70)
    print(f"Baseline Logistic Regression : PR-AUC: {base_metrics['pr_auc']:.4f} | Recall: {base_metrics['recall']:.4f} | Prec: {base_metrics['precision']:.4f} | Loss: ${base_metrics['financial_loss_dollars']:,.0f}")
    print(f"Champion Model (tau=0.50)    : PR-AUC: {champ_default_metrics['pr_auc']:.4f} | Recall: {champ_default_metrics['recall']:.4f} | Prec: {champ_default_metrics['precision']:.4f} | Loss: ${champ_default_metrics['financial_loss_dollars']:,.0f}")
    print(f"Champion Model (tau={opt_threshold:.2f})    : PR-AUC: {champ_opt_metrics['pr_auc']:.4f} | Recall: {champ_opt_metrics['recall']:.4f} | Prec: {champ_opt_metrics['precision']:.4f} | Loss: ${champ_opt_metrics['financial_loss_dollars']:,.0f}")
    print(f"Recall @ 80% Precision       : {recall_at_80p:.4f} ({recall_at_80p*100:.1f}%)")
    print(f"Recall @ 90% Precision       : {recall_at_90p:.4f} ({recall_at_90p*100:.1f}%)")
    print("=" * 70)
    
    # 1. PR Curve Plot
    fig, ax = plt.subplots(figsize=(8, 6), dpi=300)
    ax.plot(r_curve, p_curve, color="#1f77b4", lw=2.5, label=f"Champion Model (PR-AUC = {champ_opt_metrics['pr_auc']:.3f})")
    p_b, r_b, _ = precision_recall_curve(y_test, probs_baseline)
    ax.plot(r_b, p_b, color="#ff7f0e", lw=1.8, linestyle="--", label=f"Logistic Regression (PR-AUC = {base_metrics['pr_auc']:.3f})")
    ax.axhline(y_test.mean(), color="gray", linestyle=":", label=f"No-Skill Baseline ({y_test.mean()*100:.2f}%)")
    ax.scatter([champ_opt_metrics['recall']], [champ_opt_metrics['precision']], color="red", s=100, zorder=5, label=f"Operating Point (tau={opt_threshold:.2f})")
    ax.set_title("Precision-Recall Curves on Future Test Partition", fontsize=14, fontweight="bold", pad=12)
    ax.set_xlabel("Recall (Detection Rate)", fontsize=12)
    ax.set_ylabel("Precision (Positive Predictive Value)", fontsize=12)
    ax.set_xlim([0.0, 1.02])
    ax.set_ylim([0.0, 1.02])
    ax.legend(loc="lower left", frameon=True)
    plt.tight_layout()
    pr_curve_path = os.path.join(ARTIFACTS_DIR, "pr_curve.png")
    fig.savefig(pr_curve_path)
    plt.close(fig)
    print(f"Saved: {pr_curve_path}")
    
    # 2. Confusion Matrix Heatmaps
    fig, axes = plt.subplots(1, 2, figsize=(14, 5), dpi=300)
    cm_default = confusion_matrix(y_test, preds_champ_default, labels=[0, 1])
    cm_opt = confusion_matrix(y_test, preds_champ_opt, labels=[0, 1])
    
    sns.heatmap(cm_default, annot=True, fmt=",d", cmap="Blues", cbar=False, ax=axes[0],
                xticklabels=["Legit (0)", "Fraud (1)"], yticklabels=["Legit (0)", "Fraud (1)"], annot_kws={"size": 13, "weight": "bold"})
    axes[0].set_title(f"Champion Matrix: Default tau=0.50\n(Loss: ${champ_default_metrics['financial_loss_dollars']:,.0f})", fontsize=12, fontweight="bold")
    axes[0].set_ylabel("Ground Truth", fontsize=11)
    axes[0].set_xlabel("Predicted Label", fontsize=11)
    
    sns.heatmap(cm_opt, annot=True, fmt=",d", cmap="Greens", cbar=False, ax=axes[1],
                xticklabels=["Legit (0)", "Fraud (1)"], yticklabels=["Legit (0)", "Fraud (1)"], annot_kws={"size": 13, "weight": "bold"})
    axes[1].set_title(f"Champion Matrix: Tuned tau={opt_threshold:.2f}\n(Loss: ${champ_opt_metrics['financial_loss_dollars']:,.0f})", fontsize=12, fontweight="bold")
    axes[1].set_ylabel("Ground Truth", fontsize=11)
    axes[1].set_xlabel("Predicted Label", fontsize=11)
    
    plt.tight_layout()
    cm_path = os.path.join(ARTIFACTS_DIR, "confusion_matrices.png")
    fig.savefig(cm_path)
    plt.close(fig)
    print(f"Saved: {cm_path}")
    
    # 3. Cost Curve across Decision Thresholds
    thresh_grid = np.linspace(0.01, 0.99, 100)
    costs = []
    recalls = []
    precisions = []
    for t in thresh_grid:
        p_t = (probs_champion >= t).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_test, p_t, labels=[0, 1]).ravel()
        costs.append((fn * cost_fn) + (fp * cost_fp))
        recalls.append(tp / (tp + fn) if (tp + fn) > 0 else 0.0)
        precisions.append(tp / (tp + fp) if (tp + fp) > 0 else 0.0)
        
    fig, ax1 = plt.subplots(figsize=(8, 5), dpi=300)
    color_cost = "#d62728"
    ax1.set_xlabel("Decision Threshold (tau)", fontsize=12)
    ax1.set_ylabel("Total Financial Loss ($)", color=color_cost, fontsize=12, fontweight="bold")
    ax1.plot(thresh_grid, costs, color=color_cost, lw=2.5, label="Financial Loss ($)")
    ax1.tick_params(axis="y", labelcolor=color_cost)
    ax1.axvline(opt_threshold, color="black", linestyle="--", label=f"Optimal tau ({opt_threshold:.2f})")
    
    ax2 = ax1.twinx()
    ax2.set_ylabel("Metric Score", color="#1f77b4", fontsize=12)
    ax2.plot(thresh_grid, recalls, color="#2ca02c", lw=2, linestyle="-.", label="Recall")
    ax2.plot(thresh_grid, precisions, color="#1f77b4", lw=2, linestyle=":", label="Precision")
    ax2.tick_params(axis="y", labelcolor="#1f77b4")
    
    fig.suptitle("Financial Cost Trade-off Across Classification Thresholds", fontsize=13, fontweight="bold")
    fig.tight_layout()
    cost_plot_path = os.path.join(ARTIFACTS_DIR, "cost_vs_threshold.png")
    fig.savefig(cost_plot_path)
    plt.close(fig)
    print(f"Saved: {cost_plot_path}")
    
    # 4. Feature Importance Plot
    if hasattr(best_model, "feature_importances_"):
        raw_imp = best_model.feature_importances_
        feature_names = [f"V{i}" for i in range(1, 29)] + ["log_amount", "raw_amount", "sin_hour", "cos_hour"]
        if len(raw_imp) == len(feature_names):
            imp_df = pd.DataFrame({"Feature": feature_names, "Importance": raw_imp}).sort_values("Importance", ascending=False).head(15)
            fig, ax = plt.subplots(figsize=(8, 5), dpi=300)
            sns.barplot(data=imp_df, x="Importance", y="Feature", hue="Feature", legend=False, palette="viridis", ax=ax)
            ax.set_title("Top-15 Most Predictive Features (Production Model)", fontsize=13, fontweight="bold")
            ax.set_xlabel("Feature Importance Score", fontsize=11)
            plt.tight_layout()
            feat_path = os.path.join(ARTIFACTS_DIR, "feature_importance.png")
            fig.savefig(feat_path)
            plt.close(fig)
            print(f"Saved: {feat_path}")
            
    print("Evaluation completed successfully.")


if __name__ == "__main__":
    evaluate_on_test()
