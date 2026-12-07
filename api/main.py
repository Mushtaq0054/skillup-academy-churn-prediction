"""SkillUp Academy churn prediction FastAPI service.

Serves the Task 3 churn model (Class Weights @ threshold 0.44). The model
bundle is loaded exactly once at startup (FastAPI lifespan) and the
embedded preprocessing pipeline is used as trained — nothing is refit at
request time. Unseen categorical values are handled gracefully by the
pipeline's OneHotEncoder(handle_unknown='ignore').
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from model_loader import load_model_bundle, resolve_model_path
from schemas import (
    MODEL_VERSION,
    BatchPredictionRequest,
    BatchPredictionResponse,
    HealthResponse,
    PredictionResponse,
    StudentFeatures,
)

SERVICE_NAME = "SkillUp Academy Churn Prediction API"
SERVICE_DESCRIPTION = (
    "Returns a churn risk score and at-risk prediction for enrolled students "
    "so support staff can intervene early. Model: Logistic Regression with "
    "class weights and a tuned decision threshold (Task 3)."
)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load the model bundle once at startup; never per request."""
    try:
        model_path = resolve_model_path()
        bundle = load_model_bundle(model_path)
        app.state.model = bundle["pipeline"]
        app.state.model_strategy = bundle["strategy"]
        app.state.decision_threshold = float(bundle["threshold"])
        app.state.model_file = model_path.name
        app.state.load_error = None
    except Exception as exc:
        app.state.model = None
        app.state.model_strategy = None
        app.state.decision_threshold = None
        app.state.model_file = None
        app.state.load_error = str(exc)
    yield


app = FastAPI(
    title=SERVICE_NAME,
    description=SERVICE_DESCRIPTION,
    version=MODEL_VERSION,
    lifespan=lifespan,
)


def _require_model(app: FastAPI):
    """Guard for prediction endpoints: 503 when the model is unavailable."""
    if app.state.model is None:
        raise HTTPException(
            status_code=503,
            detail={
                "error": "model_unavailable",
                "message": "The churn model failed to load; prediction is disabled.",
                "cause": app.state.load_error,
            },
        )
    return app.state.model


def _predict_one(
    model, threshold: float, strategy: str, features: StudentFeatures
) -> PredictionResponse:
    """Score a single student using the trained pipeline and tuned threshold."""
    X = pd.DataFrame([features.model_dump()])
    risk_score = float(model.predict_proba(X)[:, 1][0])
    is_at_risk = risk_score >= threshold
    return PredictionResponse(
        risk_score=round(risk_score, 4),
        prediction="at_risk" if is_at_risk else "retained",
        is_at_risk=is_at_risk,
        threshold=threshold,
        model_strategy=strategy,
        model_version=MODEL_VERSION,
    )


@app.get("/", tags=["service"])
def root() -> dict:
    """Service metadata and available endpoints."""
    return {
        "service": SERVICE_NAME,
        "version": MODEL_VERSION,
        "docs": "/docs",
        "health": "/health",
        "endpoints": {
            "predict_single": "POST /predict",
            "predict_batch": "POST /predict/batch",
        },
    }


@app.get("/health", response_model=HealthResponse, tags=["service"])
def health() -> HealthResponse:
    """Report service health and model status."""
    model_loaded = app.state.model is not None
    return HealthResponse(
        status="healthy" if model_loaded else "degraded",
        model_loaded=model_loaded,
        model_strategy=app.state.model_strategy,
        decision_threshold=app.state.decision_threshold,
        model_file=app.state.model_file,
        error=app.state.load_error,
    )


@app.post(
    "/predict",
    response_model=PredictionResponse,
    tags=["prediction"],
    summary="Predict churn risk for one student",
)
def predict(student: StudentFeatures) -> PredictionResponse:
    """Return the churn risk score and at-risk label for a single student."""
    model = _require_model(app)
    return _predict_one(
        model,
        app.state.decision_threshold,
        app.state.model_strategy,
        student,
    )


@app.post(
    "/predict/batch",
    response_model=BatchPredictionResponse,
    tags=["prediction"],
    summary="Predict churn risk for a batch of students (max 100)",
)
def predict_batch(request: BatchPredictionRequest) -> BatchPredictionResponse:
    """Score up to 100 students in one request (used by the dashboard)."""
    model = _require_model(app)
    predictions = [
        _predict_one(
            model,
            app.state.decision_threshold,
            app.state.model_strategy,
            student,
        )
        for student in request.students
    ]
    return BatchPredictionResponse(predictions=predictions, count=len(predictions))


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request, exc: RequestValidationError):
    """Return a compact, structured 422 for invalid request bodies."""
    errors = [
        {
            "field": ".".join(str(loc) for loc in err["loc"]),
            "issue": err["msg"],
            "input": err.get("input"),
        }
        for err in exc.errors()
    ]
    return JSONResponse(
        status_code=422,
        content={
            "error": "validation_error",
            "message": "Request body failed validation. Check the 'errors' list.",
            "errors": errors,
        },
    )


@app.exception_handler(Exception)
async def unhandled_exception_handler(request, exc: Exception):
    """Catch-all 500 handler so clients always receive structured JSON."""
    return JSONResponse(
        status_code=500,
        content={
            "error": "internal_server_error",
            "message": "An unexpected error occurred while processing the request.",
            "detail": str(exc),
        },
    )