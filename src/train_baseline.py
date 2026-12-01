"""Baseline Logistic Regression training, honest evaluation, and leakage audit.

Trains a baseline Logistic Regression model on the prepared SkillUp Academy
training split, compares it against a majority-class DummyClassifier baseline
using minority-class (churned=1) precision, recall, and F1-score, and outputs
evaluation plots, metrics JSON, and a data leakage audit report.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import matplotlib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

matplotlib.use("Agg")
import matplotlib.pyplot as plt

DEFAULT_TRAIN_PATH = Path("data/processed/train.csv")
DEFAULT_TEST_PATH = Path("data/processed/test.csv")
DEFAULT_MODEL_PATH = Path("models/baseline_logreg.joblib")
DEFAULT_METRICS_PATH = Path("reports/baseline_metrics.json")
DEFAULT_REPORT_PATH = Path("reports/baseline_evaluation.md")
DEFAULT_FIGURES_DIR = Path("reports/figures")

SEED = 42
TARGET_COL = "churned"
DROP_COLS = ["student_id", "enrollment_date", TARGET_COL]

NUMERIC_FEATURES = [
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
CATEGORICAL_FEATURES = ["course_type", "subscription_plan"]


def load_splits(
    train_path: Path, test_path: Path
) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame, pd.Series]:
    """Load processed train and test splits and separate features/target."""
    if not train_path.exists() or not test_path.exists():
        raise FileNotFoundError(
            "Processed train/test files not found. Run 'python src/data_pipeline.py' first."
        )
    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)

    feature_cols = NUMERIC_FEATURES + CATEGORICAL_FEATURES
    X_train = train_df[feature_cols]
    y_train = train_df[TARGET_COL].astype(int)
    X_test = test_df[feature_cols]
    y_test = test_df[TARGET_COL].astype(int)
    return X_train, y_train, X_test, y_test


def build_baseline_pipeline(seed: int = SEED) -> Pipeline:
    """Build a leakage-free preprocessing + Logistic Regression pipeline."""
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERIC_FEATURES),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", drop="first"),
                CATEGORICAL_FEATURES,
            ),
        ]
    )
    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            (
                "classifier",
                LogisticRegression(max_iter=1000, random_state=seed),
            ),
        ]
    )


def evaluate_model(
    model: Pipeline | DummyClassifier,
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> dict:
    """Compute honest classification metrics focusing on the churned (1) class."""
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]
    cm = confusion_matrix(y_test, y_pred)

    return {
        "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
        "precision_churn": round(
            float(precision_score(y_test, y_pred, pos_label=1, zero_division=0)), 4
        ),
        "recall_churn": round(
            float(recall_score(y_test, y_pred, pos_label=1, zero_division=0)), 4
        ),
        "f1_churn": round(
            float(f1_score(y_test, y_pred, pos_label=1, zero_division=0)), 4
        ),
        "roc_auc": round(float(roc_auc_score(y_test, y_prob)), 4),
        "pr_auc": round(float(average_precision_score(y_test, y_prob)), 4),
        "confusion_matrix": cm.tolist(),
    }


def save_plots(
    dummy_metrics: dict,
    logreg_metrics: dict,
    figures_dir: Path,
) -> None:
    """Generate and save confusion matrix and metric comparison charts."""
    figures_dir.mkdir(parents=True, exist_ok=True)

    # 1. Side-by-side Confusion Matrices
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    configs = [
        ("Simple Baseline (All Non-Churned)", np.array(dummy_metrics["confusion_matrix"])),
        ("Baseline Logistic Regression", np.array(logreg_metrics["confusion_matrix"])),
    ]
    for ax, (title, cm) in zip(axes, configs):
        im = ax.imshow(cm, cmap="Blues")
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_xlabel("Predicted Label")
        ax.set_ylabel("True Label")
        ax.set_xticks([0, 1], labels=["Retained (0)", "Churned (1)"])
        ax.set_yticks([0, 1], labels=["Retained (0)", "Churned (1)"])
        for i in range(2):
            for j in range(2):
                color = "white" if cm[i, j] > cm.max() / 2 else "black"
                ax.text(j, i, str(cm[i, j]), ha="center", va="center", color=color, fontsize=12)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    plt.tight_layout()
    plt.savefig(figures_dir / "baseline_confusion_matrix.png", dpi=150)
    plt.close(fig)

    # 2. Honest Metrics Comparison Bar Chart
    metric_names = ["Accuracy", "Precision (Churned)", "Recall (Churned)", "F1 (Churned)"]
    dummy_vals = [
        dummy_metrics["accuracy"],
        dummy_metrics["precision_churn"],
        dummy_metrics["recall_churn"],
        dummy_metrics["f1_churn"],
    ]
    logreg_vals = [
        logreg_metrics["accuracy"],
        logreg_metrics["precision_churn"],
        logreg_metrics["recall_churn"],
        logreg_metrics["f1_churn"],
    ]

    x = np.arange(len(metric_names))
    width = 0.35
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    bars1 = ax.bar(x - width / 2, dummy_vals, width, label="Dummy Baseline (All 0s)", color="#94a3b8")
    bars2 = ax.bar(x + width / 2, logreg_vals, width, label="Baseline Logistic Regression", color="#2563eb")

    ax.set_ylabel("Score")
    ax.set_title("Simple Baseline vs. Baseline Logistic Regression (Test Set)", fontweight="bold")
    ax.set_xticks(x, metric_names)
    ax.set_ylim(0, 1.05)
    ax.legend()
    ax.grid(axis="y", linestyle="--", alpha=0.4)

    for bars in (bars1, bars2):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(
                f"{h:.2f}",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=9,
            )

    plt.tight_layout()
    plt.savefig(figures_dir / "baseline_metrics_comparison.png", dpi=150)
    plt.close(fig)


def write_evaluation_report(
    dummy_metrics: dict,
    logreg_metrics: dict,
    report_path: Path,
) -> None:
    """Write a markdown evaluation and data leakage audit report."""
    report_path.parent.mkdir(parents=True, exist_ok=True)
    cm = logreg_metrics["confusion_matrix"]
    tn, fp, fn, tp = cm[0][0], cm[0][1], cm[1][0], cm[1][1]

    content = f"""# Task 2: Baseline Model Evaluation & Data Leakage Audit

## 1. Model Comparison (Test Set: 1,000 Students, 20.0% Churned)

| Metric | Simple Baseline (Predict All Non-Churned) | Baseline Logistic Regression |
|---|---|---|
| **Accuracy** | {dummy_metrics['accuracy']:.4f} | {logreg_metrics['accuracy']:.4f} |
| **Precision (Churned = 1)** | {dummy_metrics['precision_churn']:.4f} | {logreg_metrics['precision_churn']:.4f} |
| **Recall (Churned = 1)** | {dummy_metrics['recall_churn']:.4f} | {logreg_metrics['recall_churn']:.4f} |
| **F1-Score (Churned = 1)** | {dummy_metrics['f1_churn']:.4f} | {logreg_metrics['f1_churn']:.4f} |
| **ROC-AUC** | {dummy_metrics['roc_auc']:.4f} | {logreg_metrics['roc_auc']:.4f} |
| **PR-AUC** | {dummy_metrics['pr_auc']:.4f} | {logreg_metrics['pr_auc']:.4f} |

### Confusion Matrix (Baseline Logistic Regression)
- **True Negatives (Retained correctly predicted):** {tn}
- **False Positives (Retained flagged as churn):** {fp}
- **False Negatives (Churned missed):** {fn}
- **True Positives (Churned caught):** {tp}

### Key Takeaway ("Honest Metrics")
- The simple majority-class baseline achieves **{dummy_metrics['accuracy'] * 100:.2f}% accuracy** simply by predicting every student as non-churned (`0`), yet it catches **0% of churning students** (`Recall = 0.0000`, `F1 = 0.0000`).
- Baseline Logistic Regression achieves **{logreg_metrics['recall_churn'] * 100:.2f}% recall** and **{logreg_metrics['precision_churn'] * 100:.2f}% precision** (`F1 = {logreg_metrics['f1_churn']:.4f}`, `ROC-AUC = {logreg_metrics['roc_auc']:.4f}`), demonstrating real predictive power while highlighting that default `0.50` thresholding under class imbalance still misses **{fn} out of {fn + tp} at-risk students** (to be addressed in Task 3).

---

## 2. Data Leakage Audit & Fixes

1. **Train/Test Split Before Imputation (`src/data_pipeline.py`)**
   - *Risk:* Computing median/mode on the entire dataset before splitting leaks test-set distribution statistics into training.
   - *Fix Verified:* `split_and_impute()` performs a stratified 80/20 split **first**, then computes median/mode exclusively on `train.csv` and applies those values to `test.csv`.
2. **Feature Scaling & Encoding Inside `Pipeline` (`src/train_baseline.py`)**
   - *Risk:* Fitting `StandardScaler` or `OneHotEncoder` on combined data leaks test-set mean/variance and unseen categories.
   - *Fix Applied:* Wrapped `StandardScaler` and `OneHotEncoder(handle_unknown="ignore")` inside a `ColumnTransformer` + `Pipeline` fit strictly on `X_train`.
3. **Identifier & Raw Date Exclusion (`src/train_baseline.py`)**
   - *Risk:* `student_id` (`STU_0001`–`STU_5000`) and raw `enrollment_date` strings can allow models to memorize row identifiers or cohort artifacts.
   - *Fix Applied:* Explicitly excluded `student_id` and `enrollment_date` from model features (`NUMERIC_FEATURES + CATEGORICAL_FEATURES`).
4. **Temporal Cutoff Consideration (Production Safeguard)**
   - *Risk:* In real-world deployment, features like `days_since_last_login` or `support_ticket_count` must be snapshotted at a fixed prediction horizon *before* a student actually churns; otherwise post-churn inactivity leaks the label.
   - *Action:* Documented snapshot-window requirement for production data ingestion and model card (Task 5).
"""
    report_path.write_text(content, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train and evaluate baseline Logistic Regression for churn prediction."
    )
    parser.add_argument("--train-path", type=Path, default=DEFAULT_TRAIN_PATH)
    parser.add_argument("--test-path", type=Path, default=DEFAULT_TEST_PATH)
    parser.add_argument("--model-path", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--metrics-path", type=Path, default=DEFAULT_METRICS_PATH)
    parser.add_argument("--report-path", type=Path, default=DEFAULT_REPORT_PATH)
    parser.add_argument("--figures-dir", type=Path, default=DEFAULT_FIGURES_DIR)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()

    X_train, y_train, X_test, y_test = load_splits(args.train_path, args.test_path)

    # 1. Simple majority-class baseline
    dummy = DummyClassifier(strategy="most_frequent")
    dummy.fit(X_train, y_train)
    dummy_metrics = evaluate_model(dummy, X_test, y_test)

    # 2. Baseline Logistic Regression pipeline
    logreg_pipeline = build_baseline_pipeline(seed=args.seed)
    logreg_pipeline.fit(X_train, y_train)
    logreg_metrics = evaluate_model(logreg_pipeline, X_test, y_test)

    # Persist artifacts
    args.model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(logreg_pipeline, args.model_path)

    args.metrics_path.parent.mkdir(parents=True, exist_ok=True)
    all_metrics = {
        "dummy_baseline": dummy_metrics,
        "logistic_regression_baseline": logreg_metrics,
    }
    args.metrics_path.write_text(json.dumps(all_metrics, indent=2), encoding="utf-8")

    save_plots(dummy_metrics, logreg_metrics, args.figures_dir)
    write_evaluation_report(dummy_metrics, logreg_metrics, args.report_path)

    print("=== Simple Baseline (All Non-Churned) ===")
    print(
        f"Accuracy: {dummy_metrics['accuracy']:.4f} | "
        f"Precision(1): {dummy_metrics['precision_churn']:.4f} | "
        f"Recall(1): {dummy_metrics['recall_churn']:.4f} | "
        f"F1(1): {dummy_metrics['f1_churn']:.4f}"
    )
    print("\n=== Baseline Logistic Regression ===")
    print(
        f"Accuracy: {logreg_metrics['accuracy']:.4f} | "
        f"Precision(1): {logreg_metrics['precision_churn']:.4f} | "
        f"Recall(1): {logreg_metrics['recall_churn']:.4f} | "
        f"F1(1): {logreg_metrics['f1_churn']:.4f} | "
        f"ROC-AUC: {logreg_metrics['roc_auc']:.4f} | "
        f"PR-AUC: {logreg_metrics['pr_auc']:.4f}"
    )
    print(f"\nSaved model -> {args.model_path}")
    print(f"Saved metrics -> {args.metrics_path}")
    print(f"Saved report -> {args.report_path}")
    print(f"Saved figures -> {args.figures_dir}")


if __name__ == "__main__":
    main()
