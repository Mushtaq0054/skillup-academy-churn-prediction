"""Synthetic student dataset generator for SkillUp Academy churn prediction.

Generates 5,000 realistic student records with a fixed random seed for
reproducibility and an approximate 20% target churn rate.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

DEFAULT_SEED = 42
DEFAULT_ROWS = 5000
DEFAULT_OUTPUT = Path("data/raw/student_churn_raw.csv")
TARGET_CHURN_RATE = 0.20


def _calibrate_intercept(linear_score: np.ndarray, target_rate: float) -> float:
    """Find intercept b such that mean(sigmoid(linear_score + b)) == target_rate."""
    low, high = -20.0, 20.0
    for _ in range(60):
        mid = (low + high) / 2.0
        probs = 1.0 / (1.0 + np.exp(-(linear_score + mid)))
        if probs.mean() < target_rate:
            low = mid
        else:
            high = mid
    return (low + high) / 2.0


def generate_student_dataset(
    n_rows: int = DEFAULT_ROWS,
    seed: int = DEFAULT_SEED,
    target_churn_rate: float = TARGET_CHURN_RATE,
) -> pd.DataFrame:
    """Generate a synthetic SkillUp Academy student dataset.

    Args:
        n_rows: Number of student records to generate.
        seed: Fixed random seed for reproducibility.
        target_churn_rate: Desired proportion of churned students (0-1).

    Returns:
        DataFrame containing synthetic student features and 'churned' target.
    """
    rng = np.random.default_rng(seed)

    student_ids = [f"STU_{i:04d}" for i in range(1, n_rows + 1)]

    # Enrollment dates across a 12-month window
    start_date = np.datetime64("2025-11-01")
    enrollment_offsets = rng.integers(0, 365, size=n_rows)
    enrollment_dates = pd.to_datetime(start_date) + pd.to_timedelta(
        enrollment_offsets, unit="D"
    )

    course_types = rng.choice(
        [
            "Data Science",
            "Web Development",
            "Cloud & DevOps",
            "UI/UX Design",
            "Digital Marketing",
        ],
        size=n_rows,
        p=[0.28, 0.30, 0.16, 0.14, 0.12],
    )

    subscription_plans = rng.choice(
        ["Monthly", "Quarterly", "Annual"],
        size=n_rows,
        p=[0.55, 0.25, 0.20],
    )

    age = np.clip(rng.normal(loc=26.5, scale=5.5, size=n_rows).round(), 18, 55).astype(
        int
    )

    # Engagement & performance features
    login_frequency = np.clip(
        rng.gamma(shape=2.6, scale=1.5, size=n_rows), 0.0, 14.0
    ).round(2)

    avg_session_duration_mins = np.clip(
        rng.normal(loc=38.0, scale=14.0, size=n_rows), 5.0, 120.0
    ).round(1)

    assignment_completion_rate = np.clip(
        rng.beta(a=2.5, b=1.6, size=n_rows) * 100.0, 0.0, 100.0
    ).round(2)

    quiz_avg_score = np.clip(
        0.55 * assignment_completion_rate + rng.normal(loc=32.0, scale=10.0, size=n_rows),
        0.0,
        100.0,
    ).round(2)

    days_since_last_login = np.clip(
        rng.exponential(scale=8.5, size=n_rows).round(), 0, 60
    ).astype(int)

    support_ticket_count = rng.poisson(lam=1.1, size=n_rows)
    forum_posts_count = rng.poisson(lam=2.4, size=n_rows)
    payment_failed_count = rng.choice([0, 1, 2, 3], size=n_rows, p=[0.82, 0.12, 0.04, 0.02])

    # Realistic churn log-odds combining engagement, support friction, and billing
    plan_effect = np.where(
        subscription_plans == "Monthly",
        0.55,
        np.where(subscription_plans == "Quarterly", 0.10, -0.50),
    )
    linear_score = (
        -0.38 * login_frequency
        - 0.032 * assignment_completion_rate
        - 0.015 * quiz_avg_score
        + 0.095 * days_since_last_login
        + 0.42 * support_ticket_count
        + 0.75 * payment_failed_count
        - 0.08 * forum_posts_count
        + plan_effect
    )

    intercept = _calibrate_intercept(linear_score, target_churn_rate)
    churn_probs = 1.0 / (1.0 + np.exp(-(linear_score + intercept)))
    churned = rng.binomial(n=1, p=churn_probs, size=n_rows)

    df = pd.DataFrame(
        {
            "student_id": student_ids,
            "enrollment_date": enrollment_dates.strftime("%Y-%m-%d"),
            "course_type": course_types,
            "subscription_plan": subscription_plans,
            "age": age,
            "login_frequency": login_frequency,
            "avg_session_duration_mins": avg_session_duration_mins,
            "assignment_completion_rate": assignment_completion_rate,
            "quiz_avg_score": quiz_avg_score,
            "days_since_last_login": days_since_last_login,
            "support_ticket_count": support_ticket_count,
            "forum_posts_count": forum_posts_count,
            "payment_failed_count": payment_failed_count,
            "churned": churned,
        }
    )

    # Inject realistic missing values so the data pipeline handles imputation
    missing_specs = {
        "quiz_avg_score": 0.03,
        "avg_session_duration_mins": 0.025,
        "course_type": 0.015,
    }
    for col, rate in missing_specs.items():
        mask = rng.random(n_rows) < rate
        df.loc[mask, col] = np.nan

    return df


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate synthetic student churn dataset for SkillUp Academy."
    )
    parser.add_argument(
        "--rows", type=int, default=DEFAULT_ROWS, help="Number of rows to generate."
    )
    parser.add_argument(
        "--seed", type=int, default=DEFAULT_SEED, help="Random seed for reproducibility."
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help="Output CSV path for raw dataset.",
    )
    args = parser.parse_args()

    df = generate_student_dataset(n_rows=args.rows, seed=args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.output, index=False)

    churn_rate = df["churned"].mean() * 100
    print(f"Generated {len(df)} rows -> {args.output}")
    print(f"Churn rate: {churn_rate:.2f}% ({int(df['churned'].sum())} churned)")
    print(f"Missing values:\n{df.isna().sum()[df.isna().sum() > 0]}")


if __name__ == "__main__":
    main()
