# Deployment Guide — Render (Primary) & Hugging Face Spaces (Alternative)

Deploy the SkillUp Academy churn API to a free public URL.

---

## Option A: Render (Recommended — simplest)

### 1. Push the repository to GitHub

The repo must be on GitHub (Render deploys from Git):

```bash
git push
```

### 2. Create the service (Blueprint method — auto-configured)

1. Sign up / log in at [render.com](https://render.com) (choose **Sign in with GitHub**).
2. Dashboard → **New +** → **Blueprint**.
3. Select the `skillup-academy-churn-prediction` repository → **Apply**.
4. Render reads [`render.yaml`](../render.yaml) at the repo root and configures everything:
   - Instance type: **Free**, runtime **Python** — no root directory; commands are path-qualified
   - Build: `pip install -r api/requirements.txt`
   - Start: `cd api && python -m uvicorn main:app --host 0.0.0.0 --port $PORT`
   - Python pinned to 3.11.9

Wait for the build to finish (a few minutes). The service gets a public URL like:

```
https://skillup-churn-api.onrender.com
```

### 2b. Manual method (if you prefer clicking through)

Dashboard → **New +** → **Web Service** → connect the repo, then set:

| Setting | Value |
|---|---|
| Name | `skillup-churn-api` |
| Root Directory | *(leave empty)* |
| Environment | Python 3 |
| Instance Type | Free |
| Build Command | `pip install -r api/requirements.txt` |
| Start Command | `cd api && python -m uvicorn main:app --host 0.0.0.0 --port $PORT` |

**Why path-qualified commands:** this repository has **two** `requirements.txt` files — the repo root one
(for the ML pipeline: pandas/scikit-learn) and `api/requirements.txt` (for the service: FastAPI/uvicorn).
If the build command runs in the repo root and says `pip install -r requirements.txt`, pip installs the
**wrong file**, the build still "succeeds", and the start command then fails with `No module named uvicorn`.
Prefixing `api/` removes all ambiguity. Same reason the start command `cd api` first: `main:app` must be
imported from inside `api/`.

**The start command must use `$PORT`** (Render assigns a random port at startup) — not 7860 or 8000.
`python -m uvicorn` (instead of bare `uvicorn`) is intentional: it runs the module through the same
interpreter pip installed into, avoiding PATH problems with console scripts.

### 3. How the model is found (no config needed)

`api/model_loader.py` resolves the artifact automatically. On Render the repo is cloned to `/opt/render/project/src/` and the start command `cd api` makes the service run from the `api/` subdirectory, while the loader resolves the model relative to its own file (`api/../models/churn_logreg_tuned.joblib` → `/opt/render/project/src/models/`). Nothing to copy, no env vars to set, and it works regardless of the process's working directory.

### 4. Verify the public URL

```bash
# Health: model_loaded must be true, threshold 0.44
curl https://skillup-churn-api.onrender.com/health

# Single prediction
curl -X POST https://skillup-churn-api.onrender.com/predict \
  -H "Content-Type: application/json" \
  -d '{"age":24,"login_frequency":2.5,"avg_session_duration_mins":18.0,"assignment_completion_rate":35.0,"quiz_avg_score":41.0,"days_since_last_login":27,"support_ticket_count":4,"forum_posts_count":0,"payment_failed_count":2,"course_type":"Data Science","subscription_plan":"Monthly"}'

# Unseen category must still return a sensible score
curl -X POST https://skillup-churn-api.onrender.com/predict \
  -H "Content-Type: application/json" \
  -d '{"age":24,"login_frequency":2.5,"avg_session_duration_mins":18.0,"assignment_completion_rate":35.0,"quiz_avg_score":41.0,"days_since_last_login":27,"support_ticket_count":4,"forum_posts_count":0,"payment_failed_count":2,"course_type":"Quantum Computing","subscription_plan":"Monthly"}'

# Interactive docs page
open https://skillup-churn-api.onrender.com/docs
```

### 5. Free-tier notes

- **Cold starts:** free services sleep after ~15 minutes of inactivity; the first request then takes 30–60 seconds while the service wakes up. Subsequent requests are fast. (Mention this in your submission note so the reviewer waits a moment on first hit.)
- **Auto-deploy:** every `git push` to `main` redeploys automatically.
- The service never refits anything: the model bundle loads once at startup (FastAPI lifespan) exactly as in local runs.

---

## Option B: Hugging Face Spaces (Docker SDK)

1. [huggingface.co](https://huggingface.co) → avatar → **New Space**.
2. Name `skillup-churn-api`, SDK **Docker**, template **Blank**, hardware **CPU basic — Free** (the Docker SDK itself is free; only GPU/hardware upgrades cost money), visibility **Public**.
3. Upload these files from `api/`: `main.py`, `schemas.py`, `model_loader.py`, `requirements.txt`, `Dockerfile`, `README.md`, `test_api.py` — plus `models/churn_logreg_tuned.joblib` (from outside `api/`) into the Space **root**, no subfolders.
4. Wait for the build; the Space runs on port 7860 via the `Dockerfile`.
5. Public URL: `https://<your-username>-skillup-churn-api.hf.space` — verify with the same curl checks above.

---

## After Deployment (both options)

1. Add the public URL to the repository `README.md` (Task 4 section) and `api/README.md`.
2. Commit that update — it also counts toward the multi-day commit requirement.
3. Submit on the portal: repository link + the public service URL.

## Common Failures (Render)

| Symptom | Fix |
|---|---|
| `No module named uvicorn` (or bare `uvicorn: command not found`) despite a **successful** build | pip installed the **wrong requirements.txt** — the repo root one (ML pipeline deps), not `api/requirements.txt`. In the service **Settings**, set Build Command to `pip install -r api/requirements.txt` and Start Command to `cd api && python -m uvicorn main:app --host 0.0.0.0 --port $PORT`, then **Manual Deploy → Deploy latest commit** |
| Build fails at pip install | Build command must point at `api/requirements.txt` |
| App starts then crashes: "port already in use" | Start command must bind `$PORT`, not a hardcoded number |
| `/health` returns `degraded` | Model file missing from repo — confirm `models/churn_logreg_tuned.joblib` is committed |
| Model load error in `/health` | scikit-learn major version differs from the training version (1.9.x) — requirements.txt pins `scikit-learn>=1.9,<2.0` for exactly this reason |
| First request times out | Free-tier cold start — retry after 60s |
