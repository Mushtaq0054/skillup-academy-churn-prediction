"""Shared configuration and API client for the SkillUp Academy churn dashboard."""

from __future__ import annotations

import json
import os
from pathlib import Path

import requests

DEFAULT_API_URL = "https://skillup-churn-api.onrender.com"
REQUEST_TIMEOUT_SECONDS = 75

KNOWN_COURSE_TYPES = [
    "Data Science",
    "Web Development",
    "Cloud & DevOps",
    "UI/UX Design",
    "Digital Marketing",
]

KNOWN_SUBSCRIPTION_PLANS = ["Monthly", "Quarterly", "Annual"]

REPO_ROOT = Path(__file__).resolve().parent.parent
REPORTS_DIR = REPO_ROOT / "reports"
IMBALANCE_METRICS_PATH = REPORTS_DIR / "imbalance_metrics.json"
BASELINE_METRICS_PATH = REPORTS_DIR / "baseline_metrics.json"
MODEL_CARD_PATH = REPO_ROOT / "MODEL_CARD.md"
FIGURES_DIR = REPORTS_DIR / "figures"


def get_api_url() -> str:
    """API base URL: sidebar-configurable, env-var overridable, sensible default."""
    if "CHURN_API_URL" in os.environ:
        return os.environ["CHURN_API_URL"].rstrip("/")
    return DEFAULT_API_URL


def predict_student(api_url: str, features: dict) -> dict:
    """POST one student's features to the live API and return the prediction."""
    response = requests.post(
        f"{api_url.rstrip('/')}/predict",
        json=features,
        timeout=REQUEST_TIMEOUT_SECONDS,
    )
    response.raise_for_status()
    return response.json()


def check_api_health(api_url: str) -> dict:
    """Fetch service health; return {'reachable': bool, ...} without raising."""
    try:
        response = requests.get(
            f"{api_url.rstrip('/')}/health", timeout=REQUEST_TIMEOUT_SECONDS
        )
        response.raise_for_status()
        data = response.json()
        return {"reachable": True, **data}
    except requests.RequestException as exc:
        return {"reachable": False, "error": str(exc)}


def load_json(path: Path) -> dict | None:
    """Load a metrics JSON file from the repo; None when missing."""
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError):
        return None