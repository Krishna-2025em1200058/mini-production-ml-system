"""
Data Ingestion, Leak-Free Splitting, and Feature Engineering Pipeline.
Implements:
  - Strict temporal ordering (70% Train, 15% Validation, 15% Test)
  - Diurnal cyclical hour features (sin/cos encoding)
  - Log1p amount transformation
  - Robust scaling fitted strictly on training partition
"""

import os
import sys
import numpy as np
import pandas as pd
from sklearn.preprocessing import RobustScaler
import joblib

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(CURRENT_DIR, ".."))
DATA_PATH = os.path.join(PROJECT_ROOT, "data", "creditcard_31_columns.csv")
ARTIFACTS_DIR = os.path.join(PROJECT_ROOT, "artifacts")

PCA_COLS = [f"V{i}" for i in range(1, 29)]
ENGINEERED_COLS = PCA_COLS + ["log_amount", "raw_amount", "sin_hour", "cos_hour"]
SCALE_COLS = PCA_COLS + ["log_amount", "raw_amount"]


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Vectorized feature engineering:
      - Extracts 24-hr diurnal cycle from Time (sin_hour, cos_hour)
      - Computes log1p(Amount)
      - Imputes any missing numericals with 0.0 (production safeguard)
    """
    df_copy = df.copy()
    
    # Time processing
    if "Time" in df_copy.columns:
        time_series = pd.to_numeric(df_copy["Time"], errors="coerce").fillna(0.0)
    else:
        time_series = pd.Series(0.0, index=df_copy.index)
        
    hour = (time_series // 3600) % 24
    sin_hour = np.sin(2 * np.pi * hour / 24.0)
    cos_hour = np.cos(2 * np.pi * hour / 24.0)
    
    # Amount processing
    if "Amount" in df_copy.columns:
        amount_series = pd.to_numeric(df_copy["Amount"], errors="coerce").fillna(0.0).clip(lower=0.0)
    else:
        amount_series = pd.Series(0.0, index=df_copy.index)
        
    log_amount = np.log1p(amount_series)
    
    out = pd.DataFrame(index=df_copy.index)
    for col in PCA_COLS:
        if col in df_copy.columns:
            out[col] = pd.to_numeric(df_copy[col], errors="coerce").fillna(0.0)
        else:
            out[col] = 0.0
            
    out["log_amount"] = log_amount
    out["raw_amount"] = amount_series
    out["sin_hour"] = sin_hour
    out["cos_hour"] = cos_hour
    return out


class ProductionPreprocessor:
    """
    Production Preprocessor encapsulating fitted RobustScaler and feature engineering.
    Decoupled from pickle module paths to ensure seamless cross-module serialization.
    """
    def __init__(self, scaler: RobustScaler = None):
        self.scaler = scaler if scaler is not None else RobustScaler(with_centering=True, with_scaling=True)
        self.feature_columns = ENGINEERED_COLS
        self.scale_columns = SCALE_COLS

    def fit(self, df: pd.DataFrame):
        eng_df = engineer_features(df)
        self.scaler.fit(eng_df[self.scale_columns])
        return self

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        eng_df = engineer_features(df)
        scaled_part = self.scaler.transform(eng_df[self.scale_columns])
        passthrough_part = eng_df[["sin_hour", "cos_hour"]].values
        return np.hstack([scaled_part, passthrough_part])

    def fit_transform(self, df: pd.DataFrame) -> np.ndarray:
        return self.fit(df).transform(df)

    def save(self, filepath: str = None):
        if filepath is None:
            filepath = os.path.join(ARTIFACTS_DIR, "scaler.joblib")
        joblib.dump(self.scaler, filepath)
        return filepath

    @classmethod
    def load(cls, filepath: str = None):
        if filepath is None:
            filepath = os.path.join(ARTIFACTS_DIR, "scaler.joblib")
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"Scaler artifact not found at {filepath}")
        scaler = joblib.load(filepath)
        return cls(scaler=scaler)


def load_and_split_data(data_path=DATA_PATH, train_ratio=0.70, val_ratio=0.15):
    if not os.path.exists(data_path):
        raise FileNotFoundError(f"Dataset not found at {data_path}.")
        
    print(f"Loading dataset from {data_path}...")
    df = pd.read_csv(data_path)
    df = df.sort_values("Time").reset_index(drop=True)
    
    n = len(df)
    train_end = int(n * train_ratio)
    val_end = int(n * (train_ratio + val_ratio))
    
    train_df = df.iloc[:train_end].copy()
    val_df = df.iloc[train_end:val_end].copy()
    test_df = df.iloc[val_end:].copy()
    
    print("=" * 60)
    print("TEMPORAL DATA PARTITIONING SUMMARY")
    print("=" * 60)
    for name, split in [("Train", train_df), ("Validation", val_df), ("Test", test_df)]:
        n_samples = len(split)
        n_frauds = int(split["Class"].sum())
        fraud_pct = (n_frauds / n_samples) * 100
        t_min = split["Time"].min()
        t_max = split["Time"].max()
        print(f"{name:12s}: {n_samples:,} records | {n_frauds:3d} frauds ({fraud_pct:.3f}%) | Time: [{t_min:8.1f}s -> {t_max:8.1f}s]")
    print("=" * 60)
    return train_df, val_df, test_df


def run_pipeline():
    os.makedirs(ARTIFACTS_DIR, exist_ok=True)
    train_df, val_df, test_df = load_and_split_data()
    
    # Save splits
    train_df.to_csv(os.path.join(ARTIFACTS_DIR, "train.csv"), index=False)
    val_df.to_csv(os.path.join(ARTIFACTS_DIR, "val.csv"), index=False)
    test_df.to_csv(os.path.join(ARTIFACTS_DIR, "test.csv"), index=False)
    print("Saved train.csv, val.csv, and test.csv.")
    
    # Fit preprocessor strictly on train
    preprocessor = ProductionPreprocessor()
    feature_cols = [c for c in train_df.columns if c != "Class"]
    print("Fitting preprocessor strictly on training partition...")
    preprocessor.fit(train_df[feature_cols])
    
    scaler_path = preprocessor.save()
    print(f"Successfully serialized scaler artifact to {scaler_path}")


if __name__ == "__main__":
    run_pipeline()
