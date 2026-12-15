"""Pydantic schemas for the churn prediction API."""
from __future__ import annotations

from typing import List

from pydantic import BaseModel, Field



class CustomerFeatures(BaseModel):
    recency_days: float = Field(..., ge=0, description="Days since last purchase")
    frequency: float = Field(..., ge=0, description="Number of distinct invoices")
    monetary: float = Field(..., description="Total net spend")
    avg_order_value: float = Field(..., description="Monetary / frequency")
    avg_basket_size: float = Field(..., description="Mean units per invoice")
    total_units: float = Field(..., ge=0, description="Total units purchased")
    return_rate: float = Field(..., ge=0, le=1, description="Fraction of return lines")
    engagement_score: float = Field(..., ge=0, le=1, description="Composite R/F/M score")
    frequency_trend: float = Field(..., description="Slope of monthly invoice counts")
    interpurchase_variance: float = Field(..., ge=0, description="Variance of days between invoices")
    discount_ratio: float = Field(..., ge=0, le=1, description="Fraction of discount lines")
    seasonal_concentration: float = Field(..., ge=0, le=1, description="Herfindahl of monthly spend")

class PredictionResponse(BaseModel):
    churn_probability: float = Field(..., ge=0, le=1)
    churn_prediction: int = Field(..., ge=0, le=1)
    explanation: str


class ModelInfoResponse(BaseModel):
    model_type: str
    feature_columns: List[str]
    n_features: int
    training_data_rows: int
    target: str


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool