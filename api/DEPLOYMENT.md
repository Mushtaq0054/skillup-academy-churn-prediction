# Deployment Guide — Hugging Face Spaces (Docker SDK)

Deploy the SkillUp Academy churn API to a free public URL in ~10 minutes.

## 1. Create the Space

1. Sign up / log in at [huggingface.co](https://huggingface.co).
2. Click your profile avatar → **New Space**.
3. Configure:
   - **Owner:** your username
   - **Space name:** `skillup-churn-api`
   - **SDK:** **Docker** → **Blank** template
   - **Visibility:** Public
4. Click **Create Space**.

## 2. Upload the Service Files

In the Space's **Files** tab, click **Add file → Upload files** and upload these files **from the `api/` folder** of this repository:

| File | Purpose |
|---|---|
| `main.py` | FastAPI application |
| `schemas.py` | Pydantic input/output models |
| `model_loader.py` | Startup model loading |
| `requirements.txt` | Python dependencies |
| `Dockerfile` | Space image (port 7860) |
| `README.md` | Space config (YAML frontmatter) + docs |
| `test_api.py` | Test suite (kept with the app for completeness) |

**Plus one file from outside `api/`:**

| File | Source location |
|---|---|
| `churn_logreg_tuned.joblib` | `models/churn_logreg_tuned.joblib` |

The model file goes in the Space **root**, next to `main.py` — `model_loader.resolve_model_path()` finds it there automatically.

> Tip: you can also upload via drag-and-drop in one batch. Do **not** create subfolders; all files belong in the Space root.

## 3. Wait for the Build

The Space builds the Docker image automatically on every file change. Watch the **Logs** tab:

- `pip install` finishes
- uvicorn starts: `Uvicorn running on http://0.0.0.0:7860`

A successful build shows **Running** at the top of the page.

## 4. Verify the Public URL

Your service is live at:

```
https://<your-username>-skillup-churn-api.hf.space
```

Verify all three checkpoints:

```bash
# Health: model_loaded must be true, threshold 0.44
curl https://<your-username>-skillup-churn-api.hf.space/health

# Single prediction
curl -X POST https://<your-username>-skillup-churn-api.hf.space/predict \
  -H "Content-Type: application/json" \
  -d '{"age":24,"login_frequency":2.5,"avg_session_duration_mins":18.0,"assignment_completion_rate":35.0,"quiz_avg_score":41.0,"days_since_last_login":27,"support_ticket_count":4,"forum_posts_count":0,"payment_failed_count":2,"course_type":"Data Science","subscription_plan":"Monthly"}'

# Interactive docs (the "clear API documentation page")
open https://<your-username>-skillup-churn-api.hf.space/docs
```

Also test an **unseen category** (the supervisor checks this):

```bash
curl -X POST https://<your-username>-skillup-churn-api.hf.space/predict \
  -H "Content-Type: application/json" \
  -d '{...same body..., "course_type": "Quantum Computing"}'
```

It must still return a sensible score (the pipeline's `OneHotEncoder(handle_unknown="ignore")` encodes unknown categories as all-zeros).

## 5. Common Build Failures

| Symptom | Fix |
|---|---|
| Build fails at `pip install` | Ensure `requirements.txt` uploaded to Space root, no subfolder |
| App starts but `/health` shows `degraded` | `churn_logreg_tuned.joblib` missing from Space root — upload it |
| Space builds but page shows connection refused | `Dockerfile` must use port **7860** and `README.md` frontmatter must have `app_port: 7860` |
| Old build cached | Any file edit triggers a rebuild; use **Factory rebuild** in Settings if needed |

## 6. After Deployment

1. Add the public URL to the repository `README.md` (Task 4 section).
2. Commit that update (this also counts toward the multi-day commit requirement).
3. Submit on the portal: repository link + the public Space URL.