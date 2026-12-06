"""FastAPI service for loan default prediction.

Run locally:  uvicorn app.main:app --reload
Web app:      http://127.0.0.1:8000/
API docs:     http://127.0.0.1:8000/docs
"""
from __future__ import annotations

import json
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app.schemas import BatchRequest, BatchResponse, LoanApplication, ModelInfo, Prediction
from loan_default.config import METRICS_PATH, MODEL_PATH, XGB_MODEL_PATH
from loan_default.predict import load_model, predict


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Load once at start-up so the first request is not slow
    if MODEL_PATH.exists() and XGB_MODEL_PATH.exists():
        load_model()
    yield


app = FastAPI(
    title="Loan Default Prediction API",
    description="Predicts the probability that a loan applicant will default, "
                "using an XGBoost pipeline trained on 32k historical loans.",
    version="1.0.0",
    lifespan=lifespan,
)

STATIC_DIR = Path(__file__).parent / "static"
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


def _require_model():
    if not (MODEL_PATH.exists() and XGB_MODEL_PATH.exists()):
        raise HTTPException(503, "Model not trained yet. Run: python -m loan_default.train")


@app.get("/", include_in_schema=False)
def web_app():
    """Serve the single-page web frontend."""
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api", tags=["health"])
def api_root():
    return {"message": "Loan Default Prediction API. See /docs for the interactive documentation."}


@app.get("/health", tags=["health"])
def health():
    return {"status": "ok", "model_loaded": MODEL_PATH.exists() and XGB_MODEL_PATH.exists()}


@app.get("/model-info", response_model=ModelInfo, tags=["model"])
def model_info():
    _require_model()
    bundle = load_model()
    info = {
        "model_type": type(bundle["pipeline"].named_steps["model"]).__name__,
        "threshold": round(bundle["threshold"], 4),
        "features": bundle["features"],
    }
    if METRICS_PATH.exists():
        m = json.loads(METRICS_PATH.read_text())
        info["trained_at"] = m.get("trained_at")
        info["test_roc_auc"] = m["test_metrics_tuned_threshold"]["roc_auc"]
        info["test_recall_at_threshold"] = m["test_metrics_tuned_threshold"]["recall"]
    return info


@app.post("/predict", response_model=Prediction, tags=["prediction"])
def predict_one(application: LoanApplication):
    _require_model()
    return predict([application.model_dump()])[0]


@app.post("/predict/batch", response_model=BatchResponse, tags=["prediction"])
def predict_batch(request: BatchRequest):
    _require_model()
    return {"predictions": predict([a.model_dump() for a in request.applications])}


@app.get("/model-metrics", tags=["model"])
def model_metrics():
    """Evaluation results shown on the web app's 'Model insights' page."""
    if not METRICS_PATH.exists():
        raise HTTPException(404, "metrics.json not found. Run: python -m loan_default.train")
    m = json.loads(METRICS_PATH.read_text())
    return {
        "trained_at": m["trained_at"],
        "data": m["data"],
        "threshold": m["threshold"],
        "cost_assumption": m["cost_assumption"],
        "cv_comparison": [
            {k: r[k] for k in ("model", "roc_auc_mean", "roc_auc_std", "pr_auc_mean")}
            for r in m["cv_comparison"]
        ],
        "test_at_0_5": m["test_metrics_threshold_0.5"],
        "test_at_threshold": m["test_metrics_tuned_threshold"],
        "feature_importance": m["feature_importance"],
    }
