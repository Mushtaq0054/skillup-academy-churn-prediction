"""Model bundle loading for the churn prediction API.

Loads the Task 3 model artifact (a joblib bundle containing the trained
pipeline, strategy name, and tuned decision threshold) exactly once at
service startup. The pipeline embeds the trained preprocessing
(StandardScaler + OneHotEncoder), so no refitting ever happens here.
"""

from __future__ import annotations

import os
from pathlib import Path

import joblib

REQUIRED_KEYS = {"pipeline", "strategy", "threshold"}
MODEL_FILENAME = "churn_logreg_tuned.joblib"


def resolve_model_path() -> Path:
    """Locate the model artifact across local repo and HF Space layouts."""
    candidates: list[Path] = []

    env_path = os.environ.get("CHURN_MODEL_PATH")
    if env_path:
        candidates.append(Path(env_path))

    here = Path(__file__).resolve().parent
    candidates.extend(
        [
            here / MODEL_FILENAME,
            here.parent / "models" / MODEL_FILENAME,
            Path("models") / MODEL_FILENAME,
            Path.cwd() / MODEL_FILENAME,
        ]
    )

    for candidate in candidates:
        if candidate.exists():
            return candidate

    searched = ", ".join(str(c) for c in candidates)
    raise FileNotFoundError(
        f"Model artifact '{MODEL_FILENAME}' not found. Searched: {searched}. "
        "Set the CHURN_MODEL_PATH environment variable to its location."
    )


def load_model_bundle(model_path: Path) -> dict:
    """Load and validate the model bundle, failing fast with clear errors."""
    if not model_path.exists():
        raise FileNotFoundError(f"Model file not found: {model_path}")

    bundle = joblib.load(model_path)

    if not isinstance(bundle, dict):
        raise ValueError(
            f"Unexpected model artifact type '{type(bundle).__name__}'; "
            "expected a dict with keys: pipeline, strategy, threshold."
        )

    missing = REQUIRED_KEYS - set(bundle.keys())
    if missing:
        raise ValueError(f"Model bundle is missing required keys: {sorted(missing)}")

    pipeline = bundle["pipeline"]
    if not hasattr(pipeline, "predict_proba"):
        raise ValueError("Loaded pipeline does not support predict_proba")

    threshold = bundle["threshold"]
    if not 0.0 < float(threshold) < 1.0:
        raise ValueError(f"Decision threshold out of range: {threshold}")

    return bundle