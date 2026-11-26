"""Reproducible data pipeline for SkillUp Academy student churn prediction.

Loads raw synthetic student data, validates and cleans records, performs a
stratified train/test split, imputes missing values using training-set
statistics only (preventing data leakage), and saves processed datasets.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

DEFAULT_INPUT = Path("data/raw/student_churn_raw.csv")
DEFAULT_OUTPUT_DIR = Path("data/processed")
DEFAULT_TEST_SIZE = 0.20
DEFAULT_SEED = 42

NUMERIC_COLS = [
    "age",
    "login_frequency",
    "avg_session_duration_mins",
    "assignment_completion_rate",
    "quiz_avg_score",
    "days_since_last_login",
    "support_ticket_count",
    "forum_posts_count",
    "payment_failed_count",
]
CATEGORICAL_COLS = ["course_type", "subscription_plan"]
TARGET_COL = "churned"


def load_raw_data(input_path: Path) -> pd.DataFrame:
    """Load raw CSV data and verify the file exists."""
    if not input_path.exists():
        raise FileNotFoundError(
            f"Raw dataset not found at '{input_path}'. "
            "Run 'python src/generate_data.py' first."
        )
    return pd.read_csv(input_path)


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Standardize types, remove duplicates, and enforce valid value bounds."""
    cleaned = df.copy()
    cleaned = cleaned.drop_duplicates(subset=["student_id"]).reset_index(drop=True)

    # Standardize enrollment_date format
    cleaned["enrollment_date"] = pd.to_datetime(
        cleaned["enrollment_date"], errors="coerce"
    ).dt.strftime("%Y-%m-%d")

    # Enforce realistic bounds on numeric features
    cleaned["assignment_completion_rate"] = cleaned[
        "assignment_completion_rate"
    ].clip(0.0, 100.0)
    cleaned["quiz_avg_score"] = cleaned["quiz_avg_score"].clip(0.0, 100.0)
    cleaned["login_frequency"] = cleaned["login_frequency"].clip(lower=0.0)
    cleaned["avg_session_duration_mins"] = cleaned[
        "avg_session_duration_mins"
    ].clip(lower=0.0)
    cleaned["days_since_last_login"] = cleaned["days_since_last_login"].clip(lower=0)
    cleaned["support_ticket_count"] = cleaned["support_ticket_count"].clip(lower=0)
    cleaned["forum_posts_count"] = cleaned["forum_posts_count"].clip(lower=0)
    cleaned["payment_failed_count"] = cleaned["payment_failed_count"].clip(lower=0)

    cleaned[TARGET_COL] = cleaned[TARGET_COL].astype(int)
    return cleaned


def split_and_impute(
    df: pd.DataFrame,
    test_size: float = DEFAULT_TEST_SIZE,
    seed: int = DEFAULT_SEED,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Perform stratified train/test split and impute missing values without leakage.

    Imputation statistics (median for numeric, mode for categorical) are
    computed exclusively on the training split and applied to both splits.
    """
    train_df, test_df = train_test_split(
        df,
        test_size=test_size,
        stratify=df[TARGET_COL],
        random_state=seed,
    )
    train_df = train_df.copy()
    test_df = test_df.copy()

    # Numeric imputation using training median
    for col in NUMERIC_COLS:
        if train_df[col].isna().any() or test_df[col].isna().any():
            median_val = train_df[col].median()
            train_df[col] = train_df[col].fillna(median_val)
            test_df[col] = test_df[col].fillna(median_val)

    # Categorical imputation using training mode
    for col in CATEGORICAL_COLS:
        if train_df[col].isna().any() or test_df[col].isna().any():
            mode_val = train_df[col].mode(dropna=True)[0]
            train_df[col] = train_df[col].fillna(mode_val)
            test_df[col] = test_df[col].fillna(mode_val)

    return train_df.reset_index(drop=True), test_df.reset_index(drop=True)


def run_pipeline(
    input_path: Path = DEFAULT_INPUT,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    test_size: float = DEFAULT_TEST_SIZE,
    seed: int = DEFAULT_SEED,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Execute the full data pipeline and write train/test CSVs."""
    raw_df = load_raw_data(input_path)
    missing_before = int(raw_df.isna().sum().sum())

    cleaned_df = clean_data(raw_df)
    train_df, test_df = split_and_impute(
        cleaned_df, test_size=test_size, seed=seed
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    train_path = output_dir / "train.csv"
    test_path = output_dir / "test.csv"
    train_df.to_csv(train_path, index=False)
    test_df.to_csv(test_path, index=False)

    print(f"Loaded {len(raw_df)} rows from {input_path} (missing cells: {missing_before})")
    print(
        f"Train set: {len(train_df)} rows | churn rate: {train_df[TARGET_COL].mean() * 100:.2f}% "
        f"| missing cells: {int(train_df.isna().sum().sum())} -> {train_path}"
    )
    print(
        f"Test set:  {len(test_df)} rows | churn rate: {test_df[TARGET_COL].mean() * 100:.2f}% "
        f"| missing cells: {int(test_df.isna().sum().sum())} -> {test_path}"
    )
    return train_df, test_df


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run the SkillUp Academy churn data cleaning and splitting pipeline."
    )
    parser.add_argument(
        "--input", type=Path, default=DEFAULT_INPUT, help="Path to raw CSV."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory to write train.csv and test.csv.",
    )
    parser.add_argument(
        "--test-size",
        type=float,
        default=DEFAULT_TEST_SIZE,
        help="Fraction of data reserved for test split.",
    )
    parser.add_argument(
        "--seed", type=int, default=DEFAULT_SEED, help="Random seed for splitting."
    )
    args = parser.parse_args()

    run_pipeline(
        input_path=args.input,
        output_dir=args.output_dir,
        test_size=args.test_size,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
