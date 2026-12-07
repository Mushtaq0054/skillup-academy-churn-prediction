"""Pydantic schemas for the SkillUp Academy churn prediction API.

Defines the student feature contract (with realistic validation bounds
matching the training data generator) and the prediction response models.
"""

from __future__ import annotations

from pydantic import BaseModel, Field

KNOWN_COURSE_TYPES = [
    "Data Science",
    "Web Development",
    "Cloud & DevOps",
    "UI/UX Design",
    "Digital Marketing",
]
KNOWN_SUBSCRIPTION_PLANS = ["Monthly", "Quarterly", "Annual"]

MODEL_VERSION = "1.0.0"


class StudentFeatures(BaseModel):
    """Input features for one student (must match the model's training schema)."""

    age: int = Field(
        ...,
        ge=16,
        le=60,
        description="Student age in years (training range: 18-55)",
        examples=[24],
    )
    login_frequency: float = Field(
        ...,
        ge=0,
        le=20,
        description="Average platform logins per week (training range: 0-14)",
        examples=[2.5],
    )
    avg_session_duration_mins: float = Field(
        ...,
        ge=0,
        le=180,
        description="Average study session length in minutes (training range: 5-120)",
        examples=[18.0],
    )
    assignment_completion_rate: float = Field(
        ...,
        ge=0,
        le=100,
        description="Percentage of assigned coursework completed (0-100)",
        examples=[35.0],
    )
    quiz_avg_score: float = Field(
        ...,
        ge=0,
        le=100,
        description="Average quiz score across completed assessments (0-100)",
        examples=[41.0],
    )
    days_since_last_login: int = Field(
        ...,
        ge=0,
        le=90,
        description="Days since the student's most recent login (training range: 0-60)",
        examples=[27],
    )
    support_ticket_count: int = Field(
        ...,
        ge=0,
        le=50,
        description="Number of support tickets opened by the student",
        examples=[4],
    )
    forum_posts_count: int = Field(
        ...,
        ge=0,
        le=100,
        description="Number of community/discussion forum posts",
        examples=[0],
    )
    payment_failed_count: int = Field(
        ...,
        ge=0,
        le=10,
        description="Number of failed billing/payment attempts (training range: 0-3)",
        examples=[2],
    )
    course_type: str = Field(
        ...,
        min_length=1,
        max_length=50,
        description=(
            "Enrolled course track. Known categories: "
            + ", ".join(KNOWN_COURSE_TYPES)
            + ". Unknown categories are handled gracefully (encoded as all-zeros)."
        ),
        examples=["Data Science"],
    )
    subscription_plan: str = Field(
        ...,
        min_length=1,
        max_length=20,
        description=(
            "Billing cycle. Known categories: "
            + ", ".join(KNOWN_SUBSCRIPTION_PLANS)
            + ". Unknown categories are handled gracefully (encoded as all-zeros)."
        ),
        examples=["Monthly"],
    )

    model_config = {
        "json_schema_extra": {
            "example": {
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
                "subscription_plan": "Monthly",
            }
        }
    }


class PredictionResponse(BaseModel):
    """Churn prediction output for one student."""

    risk_score: float = Field(
        ..., ge=0, le=1, description="Model-estimated probability of churning (0-1)"
    )
    prediction: str = Field(
        ...,
        description="Risk label: 'at_risk' or 'retained'",
        examples=["at_risk"],
    )
    is_at_risk: bool = Field(
        ..., description="True when risk_score >= decision threshold"
    )
    threshold: float = Field(
        ..., description="Decision threshold applied (tuned in Task 3)"
    )
    model_strategy: str = Field(
        ..., description="Imbalance-handling strategy of the served model"
    )
    model_version: str = Field(..., description="Served model bundle version")


class BatchPredictionRequest(BaseModel):
    """Batch of students to score in one request."""

    students: list[StudentFeatures] = Field(
        ...,
        min_length=1,
        max_length=100,
        description="1 to 100 student records to score",
    )


class BatchPredictionResponse(BaseModel):
    """Churn predictions for a batch of students."""

    predictions: list[PredictionResponse]
    count: int = Field(..., description="Number of predictions returned")


class HealthResponse(BaseModel):
    """Service health and model status."""

    status: str = Field(..., examples=["healthy"])
    model_loaded: bool
    model_strategy: str | None = Field(None, description="Null when model not loaded")
    decision_threshold: float | None = Field(None, description="Null when model not loaded")
    model_file: str | None = Field(None, description="Name of the loaded model artifact")
    error: str | None = Field(None, description="Load error when model is missing")