"""
Pydantic Schemas for Input Validation and API Serialization.
Provides strict schema enforcement, type validation, range constraints,
and informative rejection of malformed or invalid transaction payloads.
"""

from typing import List, Optional, Dict, Any
from pydantic import BaseModel, Field, field_validator


class TransactionInput(BaseModel):
    transaction_id: Optional[str] = Field(default=None, description="Unique transaction reference ID")
    Time: float = Field(..., ge=0.0, description="Elapsed seconds since reference epoch (>= 0.0)")
    Amount: float = Field(..., ge=0.0, description="Transaction transaction amount in monetary units (>= 0.0)")
    V1: float = Field(..., description="PCA latent component V1")
    V2: float = Field(..., description="PCA latent component V2")
    V3: float = Field(..., description="PCA latent component V3")
    V4: float = Field(..., description="PCA latent component V4")
    V5: float = Field(..., description="PCA latent component V5")
    V6: float = Field(..., description="PCA latent component V6")
    V7: float = Field(..., description="PCA latent component V7")
    V8: float = Field(..., description="PCA latent component V8")
    V9: float = Field(..., description="PCA latent component V9")
    V10: float = Field(..., description="PCA latent component V10")
    V11: float = Field(..., description="PCA latent component V11")
    V12: float = Field(..., description="PCA latent component V12")
    V13: float = Field(..., description="PCA latent component V13")
    V14: float = Field(..., description="PCA latent component V14")
    V15: float = Field(..., description="PCA latent component V15")
    V16: float = Field(..., description="PCA latent component V16")
    V17: float = Field(..., description="PCA latent component V17")
    V18: float = Field(..., description="PCA latent component V18")
    V19: float = Field(..., description="PCA latent component V19")
    V20: float = Field(..., description="PCA latent component V20")
    V21: float = Field(..., description="PCA latent component V21")
    V22: float = Field(..., description="PCA latent component V22")
    V23: float = Field(..., description="PCA latent component V23")
    V24: float = Field(..., description="PCA latent component V24")
    V25: float = Field(..., description="PCA latent component V25")
    V26: float = Field(..., description="PCA latent component V26")
    V27: float = Field(..., description="PCA latent component V27")
    V28: float = Field(..., description="PCA latent component V28")

    @field_validator("Amount")
    @classmethod
    def validate_amount(cls, v: float) -> float:
        if v < 0:
            raise ValueError("Amount cannot be negative.")
        if v > 1000000.0:
            raise ValueError("Amount exceeds single-transaction ceiling ($1,000,000.00).")
        return v

    model_config = {
        "json_schema_extra": {
            "example": {
                "transaction_id": "tx_mock_1001",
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
        }
    }


class BatchTransactionInput(BaseModel):
    transactions: List[TransactionInput] = Field(..., min_length=1, max_length=5000)


class SinglePredictionResponse(BaseModel):
    transaction_id: Optional[str] = None
    fraud_probability: float
    is_fraud: bool
    decision_threshold: float
    risk_tier: str
    action: str
    inference_latency_ms: float
    model_version: str


class BatchPredictionResponse(BaseModel):
    batch_size: int
    predictions: List[SinglePredictionResponse]
    fraud_count: int
    total_latency_ms: float
    avg_latency_per_record_ms: float


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    preprocessor_loaded: bool
    champion_model: str
    optimal_threshold: float
    model_version: str
    uptime_seconds: float
