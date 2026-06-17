"""
app/main.py  –  Customer Churn Prediction API
FastAPI wrapper around a pre-trained RandomForestClassifier.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import List, Optional

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, validator

# ── Load artefacts ────────────────────────────────────────────────────────────
BASE = Path(__file__).parent
MODEL = joblib.load(BASE / "model.joblib")
FEATURE_COLS: List[str] = joblib.load(BASE / "feature_columns.joblib")

# ── App ───────────────────────────────────────────────────────────────────────
app = FastAPI(
    title="Customer Churn Prediction API",
    description=(
        "Predict customer churn for a Telco dataset using a RandomForest "
        "model trained with SMOTE bias mitigation. "
        "See `/docs` for the interactive Swagger UI."
    ),
    version="1.0.0",
)


# ── Request schema (raw / human-readable fields) ──────────────────────────────
class CustomerInput(BaseModel):
    # Demographics
    gender: str = Field("Male", description="Male or Female")
    SeniorCitizen: int = Field(0, description="1 if senior citizen, else 0", ge=0, le=1)
    Partner: str = Field("No", description="Yes or No")
    Dependents: str = Field("No", description="Yes or No")

    # Account
    tenure: int = Field(12, description="Months with company", ge=0)
    Contract: str = Field(
        "Month-to-month",
        description="Month-to-month | One year | Two year",
    )
    PaperlessBilling: str = Field("Yes", description="Yes or No")
    PaymentMethod: str = Field(
        "Electronic check",
        description=(
            "Electronic check | Mailed check | "
            "Bank transfer | Credit card"
        ),
    )
    MonthlyCharges: float = Field(70.0, description="Monthly bill amount", ge=0)
    TotalCharges: float = Field(840.0, description="Total amount charged", ge=0)

    # Services
    PhoneService: str = Field("Yes", description="Yes or No")
    MultipleLines: str = Field(
        "No", description="Yes | No | No phone service"
    )
    InternetService: str = Field(
        "Fiber optic", description="DSL | Fiber optic | No"
    )
    OnlineSecurity: str = Field(
        "No", description="Yes | No | No internet service"
    )
    OnlineBackup: str = Field(
        "No", description="Yes | No | No internet service"
    )
    DeviceProtection: str = Field(
        "No", description="Yes | No | No internet service"
    )
    TechSupport: str = Field(
        "No", description="Yes | No | No internet service"
    )
    StreamingTV: str = Field(
        "No", description="Yes | No | No internet service"
    )
    StreamingMovies: str = Field(
        "No", description="Yes | No | No internet service"
    )

    class Config:
        json_schema_extra = {
            "example": {
                "gender": "Female",
                "SeniorCitizen": 0,
                "Partner": "Yes",
                "Dependents": "No",
                "tenure": 24,
                "Contract": "One year",
                "PaperlessBilling": "Yes",
                "PaymentMethod": "Credit card",
                "MonthlyCharges": 65.50,
                "TotalCharges": 1572.0,
                "PhoneService": "Yes",
                "MultipleLines": "No",
                "InternetService": "DSL",
                "OnlineSecurity": "Yes",
                "OnlineBackup": "No",
                "DeviceProtection": "Yes",
                "TechSupport": "No",
                "StreamingTV": "No",
                "StreamingMovies": "No",
            }
        }


class BatchInput(BaseModel):
    customers: List[CustomerInput]


# ── Response schema ───────────────────────────────────────────────────────────
class PredictionResponse(BaseModel):
    churn_prediction: str
    churn_probability: float
    no_churn_probability: float
    risk_level: str


class BatchPredictionResponse(BaseModel):
    predictions: List[PredictionResponse]
    total_customers: int
    predicted_churners: int


# ── Helper: raw input → feature vector ───────────────────────────────────────
_PAYMENT_MAP = {
    "bank transfer": "PaymentMethod_Credit card",  # placeholder — handled below
}


def _to_feature_row(c: CustomerInput) -> pd.DataFrame:
    """Convert a CustomerInput into a one-row DataFrame matching FEATURE_COLS."""
    raw = {
        "SeniorCitizen": c.SeniorCitizen,
        "tenure": c.tenure,
        "MonthlyCharges": c.MonthlyCharges,
        "TotalCharges": c.TotalCharges,
        # one-hot booleans (drop_first=True means Male=1, Female=0)
        "gender_Male": 1 if c.gender.strip().lower() == "male" else 0,
        "Partner_Yes": 1 if c.Partner.strip().lower() == "yes" else 0,
        "Dependents_Yes": 1 if c.Dependents.strip().lower() == "yes" else 0,
        "PhoneService_Yes": 1 if c.PhoneService.strip().lower() == "yes" else 0,
        # MultipleLines
        "MultipleLines_No phone service": (
            1 if c.MultipleLines.strip().lower() == "no phone service" else 0
        ),
        "MultipleLines_Yes": 1 if c.MultipleLines.strip().lower() == "yes" else 0,
        # InternetService (DSL is the dropped baseline)
        "InternetService_Fiber optic": (
            1 if c.InternetService.strip().lower() == "fiber optic" else 0
        ),
        "InternetService_No": (
            1 if c.InternetService.strip().lower() == "no" else 0
        ),
        # OnlineSecurity
        "OnlineSecurity_No internet service": (
            1 if c.OnlineSecurity.strip().lower() == "no internet service" else 0
        ),
        "OnlineSecurity_Yes": (
            1 if c.OnlineSecurity.strip().lower() == "yes" else 0
        ),
        # OnlineBackup
        "OnlineBackup_No internet service": (
            1 if c.OnlineBackup.strip().lower() == "no internet service" else 0
        ),
        "OnlineBackup_Yes": 1 if c.OnlineBackup.strip().lower() == "yes" else 0,
        # DeviceProtection
        "DeviceProtection_No internet service": (
            1 if c.DeviceProtection.strip().lower() == "no internet service" else 0
        ),
        "DeviceProtection_Yes": (
            1 if c.DeviceProtection.strip().lower() == "yes" else 0
        ),
        # TechSupport
        "TechSupport_No internet service": (
            1 if c.TechSupport.strip().lower() == "no internet service" else 0
        ),
        "TechSupport_Yes": 1 if c.TechSupport.strip().lower() == "yes" else 0,
        # StreamingTV
        "StreamingTV_No internet service": (
            1 if c.StreamingTV.strip().lower() == "no internet service" else 0
        ),
        "StreamingTV_Yes": 1 if c.StreamingTV.strip().lower() == "yes" else 0,
        # StreamingMovies
        "StreamingMovies_No internet service": (
            1 if c.StreamingMovies.strip().lower() == "no internet service" else 0
        ),
        "StreamingMovies_Yes": (
            1 if c.StreamingMovies.strip().lower() == "yes" else 0
        ),
        # Contract (Month-to-month is baseline)
        "Contract_One year": (
            1 if c.Contract.strip().lower() == "one year" else 0
        ),
        "Contract_Two year": (
            1 if c.Contract.strip().lower() == "two year" else 0
        ),
        "PaperlessBilling_Yes": (
            1 if c.PaperlessBilling.strip().lower() == "yes" else 0
        ),
        # PaymentMethod (Bank transfer is baseline)
        "PaymentMethod_Credit card": (
            1 if c.PaymentMethod.strip().lower() == "credit card" else 0
        ),
        "PaymentMethod_Electronic check": (
            1 if c.PaymentMethod.strip().lower() == "electronic check" else 0
        ),
        "PaymentMethod_Mailed check": (
            1 if c.PaymentMethod.strip().lower() == "mailed check" else 0
        ),
    }

    row = pd.DataFrame([raw])[FEATURE_COLS]
    return row


def _predict_one(c: CustomerInput) -> PredictionResponse:
    row = _to_feature_row(c)
    proba = MODEL.predict_proba(row)[0]  # [P(No), P(Yes)]
    churn_prob = float(proba[1])
    no_churn_prob = float(proba[0])
    prediction = "Yes" if churn_prob >= 0.5 else "No"

    if churn_prob >= 0.7:
        risk = "High"
    elif churn_prob >= 0.4:
        risk = "Medium"
    else:
        risk = "Low"

    return PredictionResponse(
        churn_prediction=prediction,
        churn_probability=round(churn_prob, 4),
        no_churn_probability=round(no_churn_prob, 4),
        risk_level=risk,
    )


# ── Endpoints ─────────────────────────────────────────────────────────────────
@app.get("/", tags=["Health"])
def root():
    return {"status": "ok", "message": "Customer Churn Prediction API is running."}


@app.get("/health", tags=["Health"])
def health():
    return {
        "status": "healthy",
        "model": "RandomForestClassifier (SMOTE-mitigated)",
        "features": len(FEATURE_COLS),
    }


@app.post("/predict", response_model=PredictionResponse, tags=["Prediction"])
def predict(customer: CustomerInput):
    """
    Predict churn for a **single** customer.

    Returns the churn label (`Yes`/`No`), probabilities, and a risk level
    (`Low` / `Medium` / `High`).
    """
    try:
        return _predict_one(customer)
    except Exception as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.post(
    "/predict/batch",
    response_model=BatchPredictionResponse,
    tags=["Prediction"],
)
def predict_batch(payload: BatchInput):
    """
    Predict churn for a **batch** of customers (up to 100).
    """
    if len(payload.customers) > 100:
        raise HTTPException(
            status_code=400, detail="Batch size limit is 100 customers."
        )
    try:
        preds = [_predict_one(c) for c in payload.customers]
        churners = sum(1 for p in preds if p.churn_prediction == "Yes")
        return BatchPredictionResponse(
            predictions=preds,
            total_customers=len(preds),
            predicted_churners=churners,
        )
    except Exception as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.get("/features", tags=["Info"])
def features():
    """Return the ordered list of model feature columns."""
    return {"feature_count": len(FEATURE_COLS), "features": FEATURE_COLS}
