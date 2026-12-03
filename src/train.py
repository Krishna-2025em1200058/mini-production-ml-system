"""
Model Training & Experimentation Engine for Fraud Detection System.
Implements:
  - Ground truth baselines (Dummy classifier, Standard Logistic Regression)
  - Cost-sensitive models (Balanced Logistic Regression, Balanced Random Forest, LightGBM, XGBoost)
  - Decision threshold optimization on validation partition
  - Production artifact serialization (model, metadata, thresholds)
"""

import os
import sys
import json
import time
import numpy as np
import pandas as pd
import joblib

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(CURRENT_DIR, ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.data_pipeline import ProductionPreprocessor, engineer_features

from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
import lightgbm as lgb
import xgboost as xgb

from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
    f1_score,
    confusion_matrix,
    precision_recall_curve
)

ARTIFACTS_DIR = os.path.join(PROJECT_ROOT, "artifacts")

# Financial cost parameters for credit card fraud:
# Direct fraud chargeback + loss per undetected fraud = $500
# Investigation & customer friction cost per false alarm = $20
COST_FN = 500.0
COST_FP = 20.0


def calculate_financial_loss(y_true, y_pred, cost_fn=COST_FN, cost_fp=COST_FP):
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    total_loss = (fn * cost_fn) + (fp * cost_fp)
    return total_loss, int(tp), int(fp), int(tn), int(fn)


def optimize_threshold(y_true, y_probs, metric="cost"):
    candidate_thresholds = np.linspace(0.01, 0.99, 100)
    best_thresh = 0.5
    best_score = float("inf") if metric == "cost" else -1.0
    
    threshold_records = []
    
    for th in candidate_thresholds:
        preds = (y_probs >= th).astype(int)
        loss, tp, fp, tn, fn = calculate_financial_loss(y_true, preds)
        f1_pos = f1_score(y_true, preds, pos_label=1, zero_division=0)
        f1_mac = f1_score(y_true, preds, average="macro", zero_division=0)
        
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        
        threshold_records.append({
            "threshold": float(th),
            "financial_loss": float(loss),
            "f1_positive": float(f1_pos),
            "f1_macro": float(f1_mac),
            "precision": float(prec),
            "recall": float(rec),
            "tp": tp, "fp": fp, "tn": tn, "fn": fn
        })
        
        if metric == "cost":
            if loss < best_score:
                best_score = loss
                best_thresh = th
        elif metric == "f1":
            if f1_pos > best_score:
                best_score = f1_pos
                best_thresh = th
                
    return float(best_thresh), threshold_records


def train_and_evaluate_all():
    train_path = os.path.join(ARTIFACTS_DIR, "train.csv")
    val_path = os.path.join(ARTIFACTS_DIR, "val.csv")
    
    print("Loading preprocessor and partition data...")
    preprocessor = ProductionPreprocessor.load()
    train_df = pd.read_csv(train_path)
    val_df = pd.read_csv(val_path)
    
    feature_cols = [c for c in train_df.columns if c != "Class"]
    y_train = train_df["Class"].values.astype(int)
    y_val = val_df["Class"].values.astype(int)
    
    print(f"Transforming features (Train: {len(train_df):,}, Val: {len(val_df):,})...")
    X_train_proc = preprocessor.transform(train_df[feature_cols])
    X_val_proc = preprocessor.transform(val_df[feature_cols])
    
    # Calculate negative to positive ratio for scale_pos_weight
    n_neg = int(np.sum(y_train == 0))
    n_pos = int(np.sum(y_train == 1))
    scale_pos = n_neg / max(1, n_pos)
    print(f"Class skew ratio (Neg/Pos): {scale_pos:.1f}:1")
    
    models = {
        "Dummy (Majority)": DummyClassifier(strategy="most_frequent"),
        "Standard Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
        "Cost-Sensitive Logistic Regression": LogisticRegression(class_weight="balanced", max_iter=1000, random_state=42),
        "Balanced Random Forest": RandomForestClassifier(n_estimators=100, max_depth=10, class_weight="balanced", random_state=42, n_jobs=-1),
        "LightGBM (Cost-Sensitive)": lgb.LGBMClassifier(
            n_estimators=150,
            learning_rate=0.05,
            scale_pos_weight=2.0,
            max_depth=6,
            num_leaves=31,
            min_child_samples=50,
            reg_lambda=5.0,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=42,
            n_jobs=-1,
            verbose=-1
        ),
        "XGBoost (Cost-Sensitive)": xgb.XGBClassifier(
            n_estimators=150,
            learning_rate=0.05,
            scale_pos_weight=min(scale_pos, 100.0),
            max_depth=6,
            random_state=42,
            n_jobs=-1,
            eval_metric="logloss"
        )
    }
    
    results = {}
    trained_estimators = {}
    
    print("\n" + "=" * 80)
    print("MODEL TRAINING & VALIDATION EVALUATION")
    print("=" * 80)
    
    for name, model in models.items():
        t0 = time.time()
        print(f"Training [{name}]...")
        model.fit(X_train_proc, y_train)
        fit_time = time.time() - t0
        
        if hasattr(model, "predict_proba"):
            y_val_probs = model.predict_proba(X_val_proc)[:, 1]
        else:
            y_val_probs = np.zeros(len(y_val))
            
        y_val_pred_default = (y_val_probs >= 0.5).astype(int) if hasattr(model, "predict_proba") else model.predict(X_val_proc)
        
        pr_auc = average_precision_score(y_val, y_val_probs) if hasattr(model, "predict_proba") else 0.0
        roc_auc = roc_auc_score(y_val, y_val_probs) if hasattr(model, "predict_proba") else 0.5
        f1_mac = f1_score(y_val, y_val_pred_default, average="macro", zero_division=0)
        f1_pos = f1_score(y_val, y_val_pred_default, pos_label=1, zero_division=0)
        loss_default, tp, fp, tn, fn = calculate_financial_loss(y_val, y_val_pred_default)
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        
        if hasattr(model, "predict_proba"):
            opt_thresh, th_records = optimize_threshold(y_val, y_val_probs, metric="cost")
            opt_preds = (y_val_probs >= opt_thresh).astype(int)
            loss_opt, tp_opt, fp_opt, tn_opt, fn_opt = calculate_financial_loss(y_val, opt_preds)
            f1_pos_opt = f1_score(y_val, opt_preds, pos_label=1, zero_division=0)
            rec_opt = tp_opt / (tp_opt + fn_opt) if (tp_opt + fn_opt) > 0 else 0.0
            prec_opt = tp_opt / (tp_opt + fp_opt) if (tp_opt + fp_opt) > 0 else 0.0
        else:
            opt_thresh = 0.5
            loss_opt = loss_default
            f1_pos_opt = f1_pos
            rec_opt = rec
            prec_opt = prec
            tp_opt, fp_opt, tn_opt, fn_opt = tp, fp, tn, fn
            
        results[name] = {
            "fit_time_seconds": round(fit_time, 3),
            "pr_auc": round(float(pr_auc), 4),
            "roc_auc": round(float(roc_auc), 4),
            "default_threshold": 0.5,
            "default_f1_macro": round(float(f1_mac), 4),
            "default_f1_pos": round(float(f1_pos), 4),
            "default_precision": round(float(prec), 4),
            "default_recall": round(float(rec), 4),
            "default_financial_loss": float(loss_default),
            "optimal_threshold": round(float(opt_thresh), 4),
            "optimal_f1_pos": round(float(f1_pos_opt), 4),
            "optimal_precision": round(float(prec_opt), 4),
            "optimal_recall": round(float(rec_opt), 4),
            "optimal_financial_loss": float(loss_opt),
            "optimal_confusion_matrix": {"tp": tp_opt, "fp": fp_opt, "tn": tn_opt, "fn": fn_opt}
        }
        trained_estimators[name] = model
        
        print(f"  -> PR-AUC: {pr_auc:.4f} | F1: {f1_pos:.4f} | Rec: {rec:.4f} | Prec: {prec:.4f}")
        print(f"  -> Default Cost: ${loss_default:,.0f} | Opt Cost: ${loss_opt:,.0f} (at tau={opt_thresh:.2f})")
        print(f"  -> Confusion Matrix [TP={tp_opt}, FP={fp_opt}, FN={fn_opt}, TN={tn_opt}]")
        print("-" * 80)
        
    candidate_names = [k for k in results.keys() if "Dummy" not in k]
    champion_name = sorted(candidate_names, key=lambda k: results[k]["pr_auc"], reverse=True)[0]
    print(f"\nCHAMPION MODEL SELECTED: [{champion_name}] (PR-AUC: {results[champion_name]['pr_auc']:.4f})")
    
    champion_model = trained_estimators[champion_name]
    baseline_model = trained_estimators["Standard Logistic Regression"]
    
    # Ensure inference runs single-threaded without multiprocessing process pools
    if hasattr(champion_model, "n_jobs"):
        champion_model.n_jobs = 1
    
    joblib.dump(champion_model, os.path.join(ARTIFACTS_DIR, "best_model.joblib"))
    joblib.dump(baseline_model, os.path.join(ARTIFACTS_DIR, "baseline_model.joblib"))
    
    metadata = {
        "dataset": "Credit Card Fraud Detection (ULB/Kaggle)",
        "champion_model": champion_name,
        "optimal_threshold": results[champion_name]["optimal_threshold"],
        "cost_fn_dollars": COST_FN,
        "cost_fp_dollars": COST_FP,
        "feature_columns": feature_cols,
        "comparison_results": results
    }
    
    with open(os.path.join(ARTIFACTS_DIR, "model_metadata.json"), "w") as f:
        json.dump(metadata, f, indent=2)
        
    print(f"Saved best_model.joblib, baseline_model.joblib, and model_metadata.json to {ARTIFACTS_DIR}")
    return metadata


if __name__ == "__main__":
    train_and_evaluate_all()
