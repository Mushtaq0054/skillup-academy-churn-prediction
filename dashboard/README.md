# SkillUp Academy Churn Monitoring Dashboard (Streamlit)

Live dashboard for support staff: check individual students' churn risk, review model performance, and read the model card.

## Tabs

| Tab | What it shows |
|---|---|
| 🎯 Risk Checker | Sidebar inputs for all 11 student features → churn risk score (0–1), at-risk verdict at the 0.44 threshold, feature comparison against dataset medians |
| 📊 Model Performance | Test-set metrics (recall/precision/F1/ROC-AUC), default-vs-tuned threshold table, strategy comparison, threshold tuning chart — all read from `reports/` |
| 🗂️ Model Card | The full `MODEL_CARD.md` (purpose, limitations, ethical considerations) rendered in-app |

## How it works

- **Predictions come from the live FastAPI service** (Task 4, deployed on Render). The API URL is preconfigured and editable in the sidebar; health status is shown live (free tier: first request after idle can take 30–60 s — cold start).
- **Performance metrics are read from the repository** (`reports/imbalance_metrics.json`, `reports/baseline_metrics.json`, figures) — the dashboard never recomputes metrics or re-scores test data.
- The **model card** is the same file committed at the repo root.

## Run locally

```bash
pip install -r dashboard/requirements.txt
streamlit run dashboard/app.py
```

The app opens at `http://localhost:8501`. It calls the deployed API by default; override with:

```bash
export CHURN_API_URL=http://localhost:8000   # point at a local uvicorn instance
```

## Deploy on Streamlit Community Cloud

1. Push this repository to GitHub (public).
2. [share.streamlit.io](https://share.streamlit.io) → sign in with GitHub → **New app**.
3. Configure:
   - **Repository:** `<your-github>/skillup-academy-churn-prediction`
   - **Branch:** `main`
   - **Main file path:** `dashboard/app.py`
4. Click **Deploy** — Streamlit installs `dashboard/requirements.txt` and starts the app.
5. Public URL: `https://<app-name>.streamlit.app` (confirm it loads and the Risk Checker sidebar shows the API as healthy).
6. Add the URL to the repository `README.md` and commit.

## Files

| File | Purpose |
|---|---|
| `app.py` | Streamlit application (three tabs) |
| `common.py` | API client, repo path resolution, JSON loaders |
| `requirements.txt` | Dashboard dependencies |