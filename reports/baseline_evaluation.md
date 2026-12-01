# Task 2: Baseline Model Evaluation & Data Leakage Audit

## 1. Model Comparison (Test Set: 1,000 Students, 20.0% Churned)

| Metric | Simple Baseline (Predict All Non-Churned) | Baseline Logistic Regression |
|---|---|---|
| **Accuracy** | 0.8000 | 0.8370 |
| **Precision (Churned = 1)** | 0.0000 | 0.6667 |
| **Recall (Churned = 1)** | 0.0000 | 0.3700 |
| **F1-Score (Churned = 1)** | 0.0000 | 0.4759 |
| **ROC-AUC** | 0.5000 | 0.8356 |
| **PR-AUC** | 0.2000 | 0.6187 |

### Confusion Matrix (Baseline Logistic Regression)
- **True Negatives (Retained correctly predicted):** 763
- **False Positives (Retained flagged as churn):** 37
- **False Negatives (Churned missed):** 126
- **True Positives (Churned caught):** 74

### Key Takeaway ("Honest Metrics")
- The simple majority-class baseline achieves **80.00% accuracy** simply by predicting every student as non-churned (`0`), yet it catches **0% of churning students** (`Recall = 0.0000`, `F1 = 0.0000`).
- Baseline Logistic Regression achieves **37.00% recall** and **66.67% precision** (`F1 = 0.4759`, `ROC-AUC = 0.8356`), demonstrating real predictive power while highlighting that default `0.50` thresholding under class imbalance still misses **126 out of 200 at-risk students** (to be addressed in Task 3).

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
