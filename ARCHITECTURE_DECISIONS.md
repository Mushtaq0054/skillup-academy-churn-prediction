# Architecture Decision Log — SkillUp Academy Churn Prediction & Monitoring Dashboard

Key technical choices across the project, in chronological order. Format: context → decision → rationale → consequences.

---

## ADL-01 — Synthetic data generation (Task 1)

**Context:** SkillUp Academy cannot share real student data; a realistic base is needed for development.
**Decision:** Generate 5,000 synthetic records (`src/generate_data.py`, seed 42) with behavior-driven churn log-odds, ~20% churn rate, and simulated missing values.
**Rationale:** Reproducibility (fixed seed), no privacy risk, and churn signal strong enough to train on while staying realistic (engagement ↓ risk, inactivity/billing friction ↑ risk).
**Consequences:** All metrics describe the synthetic world; production requires retraining on real data (documented in the model card).

## ADL-02 — Split-before-impute pipeline (Task 1)

**Context:** Missing-value imputation on the full dataset leaks test statistics into training.
**Decision:** `src/data_pipeline.py` performs the stratified 80/20 split **first**, computes median/mode **only on train**, applies them to test.
**Rationale:** Eliminates the most common leakage vector in tabular pipelines.
**Consequences:** Slightly more code; leakage audit (Task 2 report) confirms the property.

## ADL-03 — Preprocessing inside a sklearn Pipeline (Tasks 2–3)

**Context:** Scaler/encoder parameters fit on combined data, or refit at serving time, cause train/serve skew.
**Decision:** `StandardScaler` + `OneHotEncoder(handle_unknown="ignore", drop="first")` inside a `ColumnTransformer` + `Pipeline`, fit strictly on `X_train`, pickled with the model.
**Rationale:** The exact fitted preprocessing travels with the model; serving never refits anything.
**Consequences:** The API and any future consumer reuse one artifact; no duplicate preprocessing code to drift.

## ADL-04 — Logistic Regression baseline (Task 2)

**Context:** A simple, honest baseline is needed before complexity.
**Decision:** Plain Logistic Regression + a majority-class `DummyClassifier` for contrast.
**Rationale:** Interpretable, fast, no tuning theatre; the dummy exposes why accuracy misleads (80% accuracy, 0% recall).
**Consequences:** Established the evaluation bar (Recall 0.37, Precision 0.67 at default 0.50).

## ADL-05 — Class weights over SMOTE (Task 3)

**Context:** 80/20 imbalance; the brief allows class weights **or** SMOTE.
**Decision:** Train and compare **both**, select by OOF F2: class weights won (0.6672 vs 0.6662 — a statistical tie; class weights chosen for simplicity: no synthetic rows, no fractional one-hot artifacts).
**Rationale:** For Logistic Regression both mainly shift the operating point (ROC-AUC ~identical across strategies), so the simpler technique is preferred.
**Consequences:** Honest comparison documented in `reports/imbalance_evaluation.md`; SMOTE path retained in code.

## ADL-06 — Threshold tuned on out-of-fold CV (Task 3)

**Context:** The business wants recall; tuning the threshold on the test set would overfit test noise.
**Decision:** Sweep thresholds 0.05–0.95 on **stratified-5-fold out-of-fold train probabilities**, select F2-optimal subject to precision ≥ 0.40 → **0.44**. Test set used exactly once, for final evaluation.
**Rationale:** The operating point generalizes; the honest final numbers (Recall 0.785, Precision 0.406) are defensible.
**Consequences:** Threshold travels inside the model bundle so serving and evaluation can never diverge.

## ADL-07 — FastAPI with lifespan model loading (Task 4)

**Context:** Supervisors' most common failure modes: per-request model loading and in-endpoint refitting.
**Decision:** FastAPI app loads the joblib bundle **once** in the `lifespan` context into `app.state`; every request only calls `predict_proba()`.
**Rationale:** No per-request I/O or deserialization; fail-fast at startup if the artifact is corrupt; no train/serve skew.
**Consequences:** `/health` exposes load state (degraded → 503 on predictions with the cause).

## ADL-08 — Plain-string categories in the API schema (Task 4)

**Context:** The service must return sensible scores even for inputs never seen in training.
**Decision:** `course_type`/`subscription_plan` are validated as non-empty strings, **not** enums; the pipeline's `handle_unknown="ignore"` encoder absorbs unseen values.
**Rationale:** Enum validation would reject unseen-but-valid real-world categories with a 422; the pipeline already handles them gracefully.
**Consequences:** Explicit test (`test_predict_handles_unseen_category`) proves 200 + sensible score for `"Quantum Computing"`.

## ADL-09 — Render free tier for the API (Task 4)

**Context:** Free hosting needed; HF Spaces Docker was the first target.
**Decision:** Deploy on **Render** (Blueprint `render.yaml`, Python 3.11, path-qualified commands `pip install -r api/requirements.txt` and `cd api && python -m uvicorn ...`).
**Rationale:** Deploy-from-Git keeps repo and deployment in sync. The path-qualified commands are load-bearing: the repo has **two** requirements files (root = ML deps, `api/` = service deps), and an unqualified install silently builds the wrong one.
**Consequences:** Free tier sleeps after ~15 min idle (30–60 s cold start); documented in the portal note and dashboard UI.

## ADL-10 — Dashboard reads reports from the repo, calls the live API (Task 5)

**Context:** The dashboard must show both per-student risk and model performance.
**Decision:** Risk Checker tab calls the deployed FastAPI `/predict` (URL configurable in the sidebar); Model Performance tab reads `reports/*.json` + figures committed in the repo; Model Card tab renders `MODEL_CARD.md`.
**Rationale:** One source of truth for predictions (the served model), one for evaluation artifacts (the committed reports) — the dashboard never recomputes metrics or re-scores test data.
**Consequences:** Metrics in the UI update on every retrain+commit; prediction parity with the API is guaranteed by construction.

## ADL-11 — Streamlit Community Cloud for the dashboard (Task 5)

**Context:** Dashboard needs a free public host.
**Decision:** Deploy `dashboard/app.py` on **Streamlit Community Cloud** (deploys directly from the GitHub repo, main branch, `dashboard/app.py` as the entry file).
**Rationale:** Zero-infra, free, and shares the repo's single source of truth; no Docker or server management for a read-mostly tool.
**Consequences:** App must run with repo files present (metrics, figures, model card) — they are all committed.

## Cross-cutting decisions

- **Seeds everywhere:** 42 for generation, splits, CV folds, SMOTE, model fits → fully reproducible chain.
- **Reports as artifacts:** every task writes machine-readable JSON (`reports/*.json`) plus human reports (`.md`) and figures; the dashboard consumes them directly.
- **Private learning notes** (`learning/`, gitignored) keep study notes out of the public repo.