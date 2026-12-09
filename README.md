# SkillUp Academy Churn Prediction & Monitoring Dashboard

End-to-end Machine Learning system to identify at-risk students at **SkillUp Academy** before they churn (~20% baseline churn rate), enabling early intervention by support staff.

> **Privacy Note:** All data in this repository is 100% synthetic and generated programmatically. No real student or personal data is used.

---

## Project Structure

```text
skillup-academy-churn-prediction/
├── data/
│   ├── raw/
│   │   └── student_churn_raw.csv      # 5,000 synthetic student records (with realistic missing values)
│   └── processed/
│       ├── train.csv                  # 80% stratified training split (4,000 rows, cleaned & imputed)
│       └── test.csv                   # 20% stratified test split (1,000 rows, cleaned & imputed)
├── models/
│   ├── baseline_logreg.joblib         # Saved baseline Logistic Regression pipeline
│   └── churn_logreg_tuned.joblib      # Task 3: tuned model + chosen decision threshold
├── reports/
│   ├── baseline_evaluation.md         # Task 2 evaluation & data leakage audit report
│   ├── baseline_metrics.json          # Structured test-set metrics for baseline models
│   ├── imbalance_evaluation.md        # Task 3: imbalance handling & threshold trade-off report
│   ├── imbalance_metrics.json         # Task 3: structured metrics (strategies, sweep, final)
│   └── figures/                       # Confusion matrix & metrics comparison charts
├── api/                               # Task 4: FastAPI churn prediction service
│   ├── main.py                        # FastAPI app (model loaded once at startup)
│   ├── schemas.py                     # Pydantic input/output models with validation
│   ├── model_loader.py                # Model bundle resolution + startup loading
│   ├── test_api.py                    # Pytest suite (14 tests)
│   ├── Dockerfile                     # Hugging Face Spaces image (port 7860)
│   ├── requirements.txt               # API dependencies
│   ├── README.md                      # API docs + HF Space config
│   └── DEPLOYMENT.md                  # Deployment guide (Render primary, HF Spaces alternative)
├── dashboard/                         # Task 5: Streamlit monitoring dashboard
│   ├── app.py                         # Streamlit app (Risk Checker / Performance / Model Card)
│   ├── common.py                      # API client + repo artifact loaders
│   ├── requirements.txt               # Dashboard dependencies
│   └── README.md                      # Dashboard docs + Streamlit Cloud deploy guide
├── src/
│   ├── __init__.py
│   ├── generate_data.py               # Reproducible synthetic dataset generator (seed=42)
│   ├── data_pipeline.py               # Data loading, cleaning, leakage-free imputation & splitting
│   ├── train_baseline.py              # Baseline Logistic Regression training, evaluation & leakage audit
│   └── handle_imbalance.py            # Task 3: class weights vs SMOTE + threshold tuning
├── MODEL_CARD.md                      # Model card: purpose, metrics, limitations, ethics
├── ARCHITECTURE_DECISIONS.md          # Architecture decision log (ADL-01..11)
├── render.yaml                        # Render Blueprint for the API (free tier)
├── requirements.txt
└── README.md
```

---

## Task 1: Synthetic Data Generation & Reproducible Pipeline

### 1. Setup Environment
```bash
pip install -r requirements.txt
```

### 2. Generate Synthetic Student Dataset
Generates **5,000 rows** with a fixed random seed (`42`), realistic behavioral distributions, ~20% churn rate, and simulated missing values:
```bash
python src/generate_data.py
```
Optional arguments:
- `--rows`: Number of rows to generate (default: `5000`)
- `--seed`: Random seed for reproducibility (default: `42`)
- `--output`: Output CSV path (default: `data/raw/student_churn_raw.csv`)

### 3. Run the Data Pipeline
Loads the raw dataset, deduplicates and validates bounds, performs an **80/20 stratified train/test split**, and imputes missing values using **training-set statistics only** (median for numeric, mode for categorical) to prevent train-test data leakage:
```bash
python src/data_pipeline.py
```
Optional arguments:
- `--input`: Raw CSV path (default: `data/raw/student_churn_raw.csv`)
- `--output-dir`: Directory for processed splits (default: `data/processed`)
- `--test-size`: Test split ratio (default: `0.20`)
- `--seed`: Random seed for splitting (default: `42`)

---

## Feature Dictionary

| Feature | Type | Description |
|---|---|---|
| `student_id` | String | Unique synthetic identifier (`STU_0001` – `STU_5000`) |
| `enrollment_date` | Date (`YYYY-MM-DD`) | Date the student enrolled in the course |
| `course_type` | Categorical | Enrolled track (`Data Science`, `Web Development`, `Cloud & DevOps`, `UI/UX Design`, `Digital Marketing`) |
| `subscription_plan` | Categorical | Billing cycle (`Monthly`, `Quarterly`, `Annual`) |
| `age` | Integer | Student age in years (18–55) |
| `login_frequency` | Float | Average number of platform logins per week (0–14) |
| `avg_session_duration_mins` | Float | Average study session length in minutes (5–120) |
| `assignment_completion_rate` | Float | Percentage of assigned coursework completed (0–100%) |
| `quiz_avg_score` | Float | Average quiz score across completed assessments (0–100) |
| `days_since_last_login` | Integer | Days elapsed since the student's most recent login (0–60) |
| `support_ticket_count` | Integer | Number of support tickets opened by the student |
| `forum_posts_count` | Integer | Number of community/discussion forum posts |
| `payment_failed_count` | Integer | Number of failed billing/payment attempts (0–3) |
| `churned` | Binary (`0` / `1`) | **Target variable:** `1` = student dropped out before completion (~20%), `0` = retained (~80%) |


---

## Task 2: Baseline Model & Honest Evaluation

### Run Baseline Training & Evaluation
```bash
python src/train_baseline.py
```
This trains a baseline **Logistic Regression** pipeline (`StandardScaler` + `OneHotEncoder` inside a `ColumnTransformer`) on `data/processed/train.csv`, compares it against a majority-class `DummyClassifier` (predicting all non-churned), and saves artifacts to `models/` and `reports/`.

### Test Set Results (1,000 Students, 20.0% Churned)
| Metric | Simple Baseline (All Non-Churned) | Baseline Logistic Regression |
|---|---:|---:|
| **Accuracy** | 0.8000 | 0.8370 |
| **Precision (Churned = 1)** | 0.0000 | 0.6667 |
| **Recall (Churned = 1)** | 0.0000 | 0.3700 |
| **F1-Score (Churned = 1)** | 0.0000 | 0.4759 |
| **ROC-AUC** | 0.5000 | 0.8356 |
| **PR-AUC** | 0.2000 | 0.6187 |

- **Why Accuracy Misleads:** Predicting all `0`s gives 80% accuracy while catching **0%** of churning students (`Recall = 0.00`).
- **Baseline Insight:** Logistic Regression achieves `ROC-AUC = 0.8356` and `Precision = 0.6667`, but at the default `0.50` threshold it only catches `74 / 200` churned students (`Recall = 0.3700`). Addressing class imbalance and tuning the decision threshold is the focus of Task 3.

### Data Leakage Audit Summary
1. **Split before imputation:** `src/data_pipeline.py` splits train/test first and computes median/mode exclusively on `train.csv`.
2. **Pipeline encapsulation:** `StandardScaler` and `OneHotEncoder` are fit inside `sklearn.pipeline.Pipeline` strictly on `X_train`.
3. **Identifier exclusion:** `student_id` and raw `enrollment_date` are excluded from model features.
4. **Full report:** See [`reports/baseline_evaluation.md`](reports/baseline_evaluation.md).
---

## Task 3: Class Imbalance Handling & Decision Threshold Tuning

### Run Imbalance Handling & Threshold Tuning
```bash
pip install imbalanced-learn
python src/handle_imbalance.py
```
This trains and compares **three strategies** on the same leakage-free preprocessing — baseline (no handling), `class_weight="balanced"`, and `SMOTE` (inside an `imblearn.Pipeline`, applied only to training folds during cross-validation) — then tunes the decision threshold on **out-of-fold (OOF) cross-validated training probabilities** (stratified 5-fold, grid `0.05`–`0.95`), selecting the F2-optimal threshold subject to a **precision floor of 0.40**. The test set is never used for threshold selection.

### Strategy Comparison (Test Set, Default 0.50 Threshold)

| Metric | Baseline (No Handling) | Class Weights | SMOTE |
|---|---:|---:|---:|
| **Accuracy** | 0.8370 | 0.7620 | 0.7530 |
| **Precision (Churned = 1)** | 0.6667 | 0.4424 | 0.4299 |
| **Recall (Churned = 1)** | 0.3700 | 0.7300 | 0.7200 |
| **F1-Score (Churned = 1)** | 0.4759 | 0.5509 | 0.5383 |
| **ROC-AUC** | 0.8356 | 0.8377 | 0.8391 |
| **PR-AUC** | 0.6187 | 0.6202 | 0.6177 |

### Chosen Threshold & Rationale
- **Selected strategy: `class_weight="balanced"`** with **tuned threshold `0.44`** (F2-optimal on out-of-fold train probabilities, subject to precision >= 0.40).
- **Final test-set results:** Recall **0.7850** (catches 157/200 churners vs. 74/200 in Task 2), Precision **0.4057**, F1 **0.5349**, F2 **0.6613** — roughly 2.5 outreach contacts per true at-risk student, a workable support-staff workload.
- **Methodology:** threshold tuned on train OOF probabilities only (stratified 5-fold); the test set was used exactly once for the final honest evaluation. SMOTE runs inside a resampling pipeline so it is applied only to training folds during cross-validation.
- **Honest note:** accuracy drops (0.7620 → 0.7270) by design — the business goal is catching at-risk students, not majority-class accuracy. For Logistic Regression, class weights and SMOTE mainly shift the operating point (ROC-AUC is nearly identical across strategies); the threshold is what pins down the final precision/recall balance.
- **Artifacts:** `models/churn_logreg_tuned.joblib` (pipeline + threshold), `reports/imbalance_evaluation.md` (full trade-off documentation), `reports/imbalance_metrics.json`, and three figures (`imbalance_strategy_comparison.png`, `threshold_tuning_curves.png`, `threshold_confusion_matrices.png`).
---

## Task 4: FastAPI Churn Prediction Service

### Run the Service Locally
```bash
cd api
pip install -r requirements.txt
uvicorn main:app --reload
```
Interactive docs at `http://127.0.0.1:8000/docs`.

### Run the API Tests
```bash
cd api
pytest test_api.py -v
```
14 tests cover: health/model status, single + batch predictions, risk ordering, **unseen categories** (graceful via `OneHotEncoder(handle_unknown="ignore")`), validation errors (422: out-of-range values, missing fields, empty/oversized batches), and the docs page.

### Endpoints
| Method | Path | Description |
|---|---|---|
| GET | `/health` | Service health + model status (strategy, threshold 0.44, artifact name) |
| POST | `/predict` | Churn risk score + at-risk prediction for one student |
| POST | `/predict/batch` | Predictions for 1–100 students (for the Task 5 dashboard) |
| GET | `/docs` | Auto-generated interactive API documentation |

### Design Decisions (Supervisor's Checklist)
- **Model loaded exactly once at startup** (FastAPI `lifespan`) — never per request, and the pipeline's embedded preprocessing (`StandardScaler` + `OneHotEncoder`) is used as trained; nothing is ever refit inside the service.
- **Tuned threshold 0.44 travels with the model** inside `churn_logreg_tuned.joblib`; the serving logic reads it from the bundle, so predictions are always consistent with the Task 3 evaluation.
- **Error handling:** structured 422 (per-field validation errors), 503 when the model is unavailable (with cause), structured 500 catch-all, and a `degraded` health state — clients always get clean JSON, never raw tracebacks.
- **Deployment:** Render free tier (Blueprint in [`render.yaml`](render.yaml) — root directory `api`, Python 3.11, start command binds Render's `$PORT`). Full step-by-step guide in [`api/DEPLOYMENT.md`](api/DEPLOYMENT.md) (Hugging Face Spaces Docker is a documented alternative); API reference in [`api/README.md`](api/README.md).

> **Public URL:** _(add the deployed service URL here after deployment)_
---

## Task 5: Streamlit Dashboard & Model Card

### Run the Dashboard Locally
```bash
pip install -r dashboard/requirements.txt
streamlit run dashboard/app.py
```

### Dashboard Tabs
| Tab | Contents |
|---|---|
| 🎯 **Risk Checker** | All 11 student features in the sidebar → live churn risk score from the deployed API, at-risk verdict at threshold 0.44, visual gauge, and feature comparison vs. dataset medians |
| 📊 **Model Performance** | Test-set metrics (Recall 0.785, Precision 0.406, F1 0.535), default-0.50-vs-tuned-0.44 comparison, Task 3 strategy table, and the threshold tuning chart — read straight from `reports/` |
| 🗂️ **Model Card** | The full `MODEL_CARD.md` rendered in-app |

### Design
- **Predictions come from the live FastAPI service** (Task 4) — the dashboard never loads the model itself, so UI and API can never disagree; the API URL is editable in the sidebar with live health status.
- **Metrics come from committed reports** — the dashboard never recomputes evaluation or re-scores test data.
- **Deployment:** Streamlit Community Cloud (free, deploys from GitHub: repo → `main` branch → `dashboard/app.py`). Guide in [`dashboard/README.md`](dashboard/README.md).

> **Public URL:** _(add the deployed dashboard URL here after deployment)_

### Model Card & Architecture Decision Log
- [`MODEL_CARD.md`](MODEL_CARD.md) — purpose, intended use, training data, full metrics, limitations (synthetic data, temporal snapshot, recall-first trade-off, calibration caveat), and ethical considerations (human-in-the-loop, fairness, privacy, misuse prevention).
- [`ARCHITECTURE_DECISIONS.md`](ARCHITECTURE_DECISIONS.md) — the project deliverable "architecture decision log": 11 decisions (ADL-01..11) covering data generation, leakage prevention, model selection, threshold tuning, serving, and deployment, each with context → decision → rationale → consequences.

---

## Project Deliverables Map

| Deliverable (from the project brief) | Where |
|---|---|
| GitHub repository with data pipeline, model training, and evaluation scripts | `src/` (Tasks 1–3), `reports/` |
| FastAPI service deployed on a free host | `api/` + `render.yaml` → Render free tier |
| Streamlit dashboard deployed on a free host | `dashboard/` → Streamlit Community Cloud |
| Model card and handover documentation | `MODEL_CARD.md` (handover section included) |
| Architecture decision log | `ARCHITECTURE_DECISIONS.md` |
