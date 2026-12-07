"""Pytest suite for the churn prediction API.

Covers the mentor checklist: valid predictions, sensible scores on unseen
inputs, and proper error handling (422 validation, batch limits).
Run from the api/ directory: pytest test_api.py -v
"""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from main import app

HIGH_RISK_STUDENT = {
    "age": 24,
    "login_frequency": 1.0,
    "avg_session_duration_mins": 10.0,
    "assignment_completion_rate": 20.0,
    "quiz_avg_score": 35.0,
    "days_since_last_login": 45,
    "support_ticket_count": 6,
    "forum_posts_count": 0,
    "payment_failed_count": 3,
    "course_type": "Data Science",
    "subscription_plan": "Monthly",
}

LOW_RISK_STUDENT = {
    "age": 28,
    "login_frequency": 9.0,
    "avg_session_duration_mins": 60.0,
    "assignment_completion_rate": 92.0,
    "quiz_avg_score": 88.0,
    "days_since_last_login": 2,
    "support_ticket_count": 0,
    "forum_posts_count": 5,
    "payment_failed_count": 0,
    "course_type": "Web Development",
    "subscription_plan": "Annual",
}


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as test_client:
        yield test_client


def test_root_returns_service_metadata(client):
    response = client.get("/")
    assert response.status_code == 200
    body = response.json()
    assert "SkillUp Academy" in body["service"]
    assert body["endpoints"]["predict_single"] == "POST /predict"


def test_health_reports_loaded_model(client):
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "healthy"
    assert body["model_loaded"] is True
    assert body["model_strategy"] == "class_weights"
    assert body["decision_threshold"] == 0.44
    assert body["model_file"] == "churn_logreg_tuned.joblib"


def test_predict_high_risk_student(client):
    response = client.post("/predict", json=HIGH_RISK_STUDENT)
    assert response.status_code == 200
    body = response.json()
    assert 0.0 <= body["risk_score"] <= 1.0
    assert body["is_at_risk"] is True
    assert body["prediction"] == "at_risk"
    assert body["threshold"] == 0.44
    assert body["model_strategy"] == "class_weights"


def test_predict_low_risk_student(client):
    response = client.post("/predict", json=LOW_RISK_STUDENT)
    assert response.status_code == 200
    body = response.json()
    assert 0.0 <= body["risk_score"] <= 1.0
    assert body["is_at_risk"] is False
    assert body["prediction"] == "retained"


def test_predict_risk_ordering_is_sensible(client):
    high = client.post("/predict", json=HIGH_RISK_STUDENT).json()
    low = client.post("/predict", json=LOW_RISK_STUDENT).json()
    assert high["risk_score"] > low["risk_score"]


def test_predict_handles_unseen_category(client):
    """Supervisor check: unseen inputs must still return a sensible score."""
    unseen = dict(HIGH_RISK_STUDENT, course_type="Quantum Computing")
    response = client.post("/predict", json=unseen)
    assert response.status_code == 200
    body = response.json()
    assert 0.0 <= body["risk_score"] <= 1.0
    assert body["prediction"] in {"at_risk", "retained"}


def test_predict_rejects_out_of_range_age(client):
    invalid = dict(HIGH_RISK_STUDENT, age=200)
    response = client.post("/predict", json=invalid)
    assert response.status_code == 422
    assert response.json()["error"] == "validation_error"


def test_predict_rejects_negative_value(client):
    invalid = dict(HIGH_RISK_STUDENT, login_frequency=-5.0)
    response = client.post("/predict", json=invalid)
    assert response.status_code == 422


def test_predict_rejects_missing_field(client):
    invalid = {key: value for key, value in HIGH_RISK_STUDENT.items() if key != "quiz_avg_score"}
    response = client.post("/predict", json=invalid)
    assert response.status_code == 422
    errors = response.json()["errors"]
    assert any(err["field"].endswith("quiz_avg_score") for err in errors)


def test_predict_rejects_empty_category_string(client):
    invalid = dict(HIGH_RISK_STUDENT, subscription_plan="")
    response = client.post("/predict", json=invalid)
    assert response.status_code == 422


def test_batch_prediction(client):
    payload = {"students": [HIGH_RISK_STUDENT, LOW_RISK_STUDENT]}
    response = client.post("/predict/batch", json=payload)
    assert response.status_code == 200
    body = response.json()
    assert body["count"] == 2
    assert len(body["predictions"]) == 2
    assert body["predictions"][0]["is_at_risk"] is True
    assert body["predictions"][1]["is_at_risk"] is False


def test_batch_rejects_empty_list(client):
    response = client.post("/predict/batch", json={"students": []})
    assert response.status_code == 422


def test_batch_rejects_over_limit(client):
    students = [HIGH_RISK_STUDENT] * 101
    response = client.post("/predict/batch", json={"students": students})
    assert response.status_code == 422


def test_docs_page_available(client):
    response = client.get("/docs")
    assert response.status_code == 200
    assert "swagger" in response.text.lower()