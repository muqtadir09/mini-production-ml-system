"""Strict Pydantic v2 request/response schemas for the fraud detection REST API."""

from __future__ import annotations

import math
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


class TransactionRequest(BaseModel):
    """Single financial transaction payload for real-time fraud scoring."""

    model_config = ConfigDict(extra="forbid")

    transaction_id: str = Field(..., min_length=1, max_length=64, examples=["TXN-000123"])
    Time: float = Field(..., ge=0.0, description="Seconds elapsed since reference epoch")
    Amount: float = Field(..., ge=0.0, le=10_000_000.0, description="Transaction amount in EUR")
    V1: float
    V2: float
    V3: float
    V4: float
    V5: float
    V6: float
    V7: float
    V8: float
    V9: float
    V10: float
    V11: float
    V12: float
    V13: float
    V14: float
    V15: float
    V16: float
    V17: float
    V18: float
    V19: float
    V20: float
    V21: float
    V22: float
    V23: float
    V24: float
    V25: float
    V26: float
    V27: float
    V28: float

    @field_validator("*", mode="after")
    @classmethod
    def check_finite_floats(cls, value: object) -> object:
        if isinstance(value, float) and not math.isfinite(value):
            raise ValueError("Numeric values must be finite (NaN/Inf are not allowed).")
        return value


class BatchTransactionRequest(BaseModel):
    """Micro-batch JSON payload for scoring multiple transactions in one call."""

    model_config = ConfigDict(extra="forbid")

    transactions: list[TransactionRequest] = Field(..., min_length=1, max_length=1000)


class TransactionPrediction(BaseModel):
    """Prediction response returned by the real-time fraud scoring endpoint."""

    transaction_id: str
    fraud_probability: float = Field(..., ge=0.0, le=1.0)
    is_fraud: bool
    risk_tier: Literal["LOW", "MEDIUM", "HIGH", "CRITICAL"]
    decision_threshold: float
    model_version: str
    fallback_used: bool
    latency_ms: float


class BatchTransactionResponse(BaseModel):
    """Response returned by the micro-batch JSON prediction endpoint."""

    count: int
    flagged_fraud_count: int
    fallback_used: bool
    total_latency_ms: float
    predictions: list[TransactionPrediction]


class HealthResponse(BaseModel):
    """Operational health-check payload for liveness/readiness probes."""

    status: Literal["healthy", "degraded"]
    model_loaded: bool
    champion_model: str
    model_version: str
    decision_threshold: float
    degraded_mode: bool
    uptime_seconds: float
