"""M11b FastAPI service exposing the churn prediction model.

Endpoints (PRD Section 12.1):
  * GET  /health              -> service health
  * GET  /model-info          -> model metadata
  * POST /predict             -> single-customer prediction + plain-language explanation
  * POST /predict/batch       -> batch scoring (CSV upload)
"""
from __future__ import annotations

import io
import time

import joblib
import pandas as pd
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import JSONResponse

from api.schemas import (
    CustomerFeatures,
    HealthResponse,
    ModelInfoResponse,
    PredictionResponse,
)
from src.utils.config import resolve
from src.utils.logger import get_logger

log = get_logger("api")

app = FastAPI(title="Vantara Customer Intelligence API", version="1.0")

# Load model + feature list once at startup (no per-request retraining).
_artifact_dir = resolve("models_artifacts")
try:
    _model = joblib.load(_artifact_dir / "churn_xgboost.joblib")
    _feat_cols = joblib.load(_artifact_dir / "feature_columns.joblib")
    _model_loaded = True
    log.info("model loaded with %d features", len(_feat_cols))
except Exception as e:
    _model = None
    _feat_cols = []
    _model_loaded = False
    log.error("model artifact not found: %s", e)


@app.get("/health", response_model=HealthResponse)
def health():
    return {"status": "ok", "model_loaded": _model_loaded}


@app.get("/model-info", response_model=ModelInfoResponse)
def model_info():
    if not _model_loaded:
        raise HTTPException(status_code=503, detail="model not loaded")
    train = pd.read_parquet(resolve("data/processed/churn_train.parquet"))
    return {
        "model_type": type(_model).__name__,
        "feature_columns": _feat_cols,
        "n_features": len(_feat_cols),
        "training_data_rows": len(train),
        "target": "churn",
    }


@app.post("/predict", response_model=PredictionResponse)
def predict(cust: CustomerFeatures):
    if not _model_loaded:
        raise HTTPException(status_code=503, detail="model not loaded")

    t0 = time.perf_counter()
    df = pd.DataFrame([cust.model_dump()])
    # Align to the exact training feature columns; missing -> 0.0.
    X = df.reindex(columns=_feat_cols, fill_value=0.0)
    proba = float(_model.predict_proba(X)[:, 1][0])
    pred = int(proba >= 0.5)

    # Plain-language explanation: top 3 features by |SHAP contribution|
    try:
        import shap
        explainer = shap.TreeExplainer(_model)
        sv = explainer.shap_values(X)
        if isinstance(sv, list):
            sv = sv[1]
        row = pd.Series(sv[0], index=_feat_cols).sort_values(key=abs, ascending=False).head(3)
        parts = [
            f"{f}={cust.model_dump()[f]:.2f} ({'increases' if v > 0 else 'decreases'} risk)"
            for f, v in row.items()
        ]
        explanation = "Flagged because: " + "; ".join(parts) + "."
    except Exception as e:
        explanation = f"model prediction (explanation unavailable: {e})"

    elapsed_ms = (time.perf_counter() - t0) * 1000
    log.info("/predict prob=%.3f pred=%d elapsed=%.1fms", proba, pred, elapsed_ms)
    return {
        "churn_probability": proba,
        "churn_prediction": pred,
        "explanation": explanation,
    }


@app.post("/predict/batch")
async def predict_batch(file: UploadFile = File(...)):
    if not _model_loaded:
        raise HTTPException(status_code=503, detail="model not loaded")
    if not file.filename.endswith(".csv"):
        raise HTTPException(status_code=400, detail="file must be a CSV")
    contents = await file.read()
    df = pd.read_csv(io.BytesIO(contents))
    missing = [c for c in _feat_cols if c not in df.columns]
    if missing:
        raise HTTPException(status_code=400, detail=f"missing columns: {missing}")

    X = df[_feat_cols].fillna(0.0)
    proba = _model.predict_proba(X)[:, 1]
    pred = (proba >= 0.5).astype(int)
    return JSONResponse({
        "n_rows": int(len(df)),
        "churn_probabilities": proba.tolist(),
        "churn_predictions": pred.tolist(),
    })