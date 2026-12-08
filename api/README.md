---
title: SkillUp Academy Churn Prediction API
emoji: 🎓
colorFrom: blue
colorTo: indigo
sdk: docker
app_port: 7860
pinned: false
---

# SkillUp Academy Churn Prediction API

FastAPI service serving the SkillUp Academy churn model (Logistic Regression with class weights, decision threshold **0.44** — tuned in Task 3). Accepts student features and returns a churn **risk score** and **at-risk prediction**.

The model bundle (`churn_logreg_tuned.joblib`) is loaded **once at startup** via FastAPI's lifespan — never per request — and the embedded preprocessing pipeline (`StandardScaler` + `OneHotEncoder`) is used exactly as trained. Unseen categorical values are handled gracefully by `OneHotEncoder(handle_unknown="ignore")`.

## Endpoints

| Method | Path | Description |
|---|---|---|
| GET | `/` | Service metadata and endpoint list |
| GET | `/health` | Service health + model status (strategy, threshold, artifact name) |
| POST | `/predict` | Churn risk score and prediction for **one** student |
| POST | `/predict/batch` | Predictions for **1–100** students in one request |
| GET | `/docs` | Auto-generated interactive API documentation (Swagger UI) |

## Example Request

```bash
curl -X POST "https://<your-space-url>/predict" \
  -H "Content-Type: application/json" \
  -d '{
    "age": 24,
    "login_frequency": 2.5,
    "avg_session_duration_mins": 18.0,
    "assignment_completion_rate": 35.0,
    "quiz_avg_score": 41.0,
    "days_since_last_login": 27,
    "support_ticket_count": 4,
    "forum_posts_count": 0,
    "payment_failed_count": 2,
    "course_type": "Data Science",
    "subscription_plan": "Monthly"
  }'
```

## Example Response

```json
{
  "risk_score": 0.8123,
  "prediction": "at_risk",
  "is_at_risk": true,
  "threshold": 0.44,
  "model_strategy": "class_weights",
  "model_version": "1.0.0"
}
```

## Input Validation & Error Handling

- All numeric features are range-validated (e.g., `age` 16–60, rates 0–100); invalid values return a structured **422** with a per-field error list.
- Missing fields, empty category strings, empty batches, and batches over 100 students also return **422**.
- If the model artifact is missing or corrupt, `/health` reports `degraded` and prediction endpoints return **503** with the cause.
- Unexpected server errors return a structured **500** (never a raw traceback).

## Run Locally

```bash
cd api
pip install -r requirements.txt
uvicorn main:app --reload
# Interactive docs: http://127.0.0.1:8000/docs
```

The service locates the model automatically (repo layout `../models/churn_logreg_tuned.joblib`, or next to the app files, or via the `CHURN_MODEL_PATH` environment variable).

## Run Tests

```bash
cd api
pytest test_api.py -v
```

The suite covers valid predictions, risk ordering, unseen categories, validation errors (422), batch limits, and the health endpoint.

## Deploy (Render — Primary)

See [`DEPLOYMENT.md`](DEPLOYMENT.md) for the step-by-step guide. The repo root contains a `render.yaml` Blueprint (free plan, root directory `api`, start command binds Render's `$PORT`), so Render auto-configures the service — just connect the repository and apply. Hugging Face Spaces (Docker, port 7860) remains a documented alternative in the same guide.