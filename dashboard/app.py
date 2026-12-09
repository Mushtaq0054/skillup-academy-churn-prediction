"""SkillUp Academy churn prediction dashboard (Streamlit).

Tabs:
1. Risk Checker     - support staff input student features, see churn risk.
2. Model Performance- evaluation metrics and charts from the training reports.
3. Model Card       - the model card rendered in-app.

The Risk Checker calls the deployed FastAPI service (Task 4); the
performance tab reads metrics committed in the repository.
"""

from __future__ import annotations

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from common import (
    BASELINE_METRICS_PATH,
    FIGURES_DIR,
    IMBALANCE_METRICS_PATH,
    KNOWN_COURSE_TYPES,
    KNOWN_SUBSCRIPTION_PLANS,
    MODEL_CARD_PATH,
    check_api_health,
    get_api_url,
    load_json,
    predict_student,
)

matplotlib.use("Agg")

st.set_page_config(
    page_title="SkillUp Academy - Churn Monitoring",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_data(ttl=300, show_spinner=False)
def fetch_api_health(api_url: str) -> dict:
    return check_api_health(api_url)


def render_sidebar() -> tuple[str, dict]:
    """API settings + student feature inputs; returns (api_url, features)."""
    st.sidebar.header("⚙️ Service")

    api_url = st.sidebar.text_input(
        "FastAPI service URL",
        value=get_api_url(),
        help="Base URL of the deployed churn prediction API (Task 4).",
    ).rstrip("/")

    health = fetch_api_health(api_url)
    if health["reachable"]:
        if health.get("model_loaded"):
            st.sidebar.success(
                f"API healthy — model loaded (threshold {health.get('decision_threshold')})"
            )
        else:
            st.sidebar.error("API reachable but model not loaded (degraded).")
    else:
        st.sidebar.warning(
            "API unreachable (free tier may be waking up — 30-60s cold start)."
        )

    st.sidebar.header("👩‍🎓 Student Features")

    course_type = st.sidebar.selectbox("Course type", KNOWN_COURSE_TYPES)
    subscription_plan = st.sidebar.selectbox("Subscription plan", KNOWN_SUBSCRIPTION_PLANS)

    st.sidebar.subheader("Profile & engagement")
    age = st.sidebar.slider("Age (years)", 16, 60, 24)
    login_frequency = st.sidebar.slider(
        "Login frequency (per week)", 0.0, 20.0, 2.5, 0.1
    )
    avg_session_duration_mins = st.sidebar.slider(
        "Avg session duration (mins)", 0.0, 180.0, 18.0, 1.0
    )
    days_since_last_login = st.sidebar.slider(
        "Days since last login", 0, 90, 27
    )

    st.sidebar.subheader("Performance")
    assignment_completion_rate = st.sidebar.slider(
        "Assignment completion rate (%)", 0.0, 100.0, 35.0, 1.0
    )
    quiz_avg_score = st.sidebar.slider("Quiz average score", 0.0, 100.0, 41.0, 1.0)

    st.sidebar.subheader("Support & billing")
    support_ticket_count = st.sidebar.slider("Support tickets", 0, 50, 4)
    forum_posts_count = st.sidebar.slider("Forum posts", 0, 100, 0)
    payment_failed_count = st.sidebar.slider("Failed payments", 0, 10, 2)

    features = {
        "age": age,
        "login_frequency": login_frequency,
        "avg_session_duration_mins": avg_session_duration_mins,
        "assignment_completion_rate": assignment_completion_rate,
        "quiz_avg_score": quiz_avg_score,
        "days_since_last_login": days_since_last_login,
        "support_ticket_count": support_ticket_count,
        "forum_posts_count": forum_posts_count,
        "payment_failed_count": payment_failed_count,
        "course_type": course_type,
        "subscription_plan": subscription_plan,
    }
    return api_url, features


def render_risk_checker(api_url: str, features: dict) -> None:
    st.header("🎯 Churn Risk Checker")
    st.caption(
        "Enter a student's features in the sidebar, then check their churn risk. "
        "Scores come from the deployed FastAPI service (Logistic Regression, "
        "class weights, decision threshold 0.44)."
    )

    if st.button("Check churn risk", type="primary", use_container_width=True):
        with st.spinner("Contacting prediction service…"):
            try:
                result = predict_student(api_url, features)
            except Exception as exc:
                st.error(
                    f"Prediction service error: {exc}. If the free tier was "
                    "asleep, wait ~60 seconds and try again."
                )
                return

        risk = float(result["risk_score"])
        threshold = float(result["threshold"])
        at_risk = bool(result["is_at_risk"])

        left, right = st.columns([2, 1])

        with left:
            delta = risk - threshold
            st.metric(
                label="Churn risk score",
                value=f"{risk:.1%}",
                delta=f"{delta:+.1%} vs threshold" if delta != 0 else "at threshold",
                delta_color="inverse",
            )
            if at_risk:
                st.error(
                    f"⚠️ **{result['prediction'].replace('_', ' ').upper()}** — "
                    "this student is flagged for early intervention by support staff."
                )
            else:
                st.success(
                    f"✅ **{result['prediction'].upper()}** — "
                    "no intervention needed at the current threshold."
                )
            st.caption(
                f"Decision threshold {threshold:.2f} • model strategy: "
                f"`{result['model_strategy']}` • version {result['model_version']} "
                "• served by the live FastAPI API."
            )

        with right:
            fig, ax = plt.subplots(figsize=(3.2, 3.2))
            angles = np.linspace(0, 1, 100)
            ax.fill_between(angles, 1, 0, color="#e2e8f0")
            ax.fill_between(angles, risk, 0, color="#dc2626" if at_risk else "#16a34a")
            ax.axvline(threshold, color="#111827", linestyle="--", linewidth=1)
            ax.text(threshold + 0.02, 0.5, "threshold", rotation=90, fontsize=8, va="center")
            ax.set_xlim(0, 1)
            ax.set_ylim(0, 1)
            ax.axis("off")
            st.pyplot(fig, clear_figure=True)

        st.subheader("How this student compares")
        engagement = pd.DataFrame(
            {
                "Feature": [
                    "Login frequency / wk",
                    "Session duration (min)",
                    "Assignment completion %",
                    "Quiz average score",
                    "Days since last login",
                    "Support tickets",
                    "Failed payments",
                ],
                "This student": [
                    features["login_frequency"],
                    features["avg_session_duration_mins"],
                    features["assignment_completion_rate"],
                    features["quiz_avg_score"],
                    features["days_since_last_login"],
                    features["support_ticket_count"],
                    features["payment_failed_count"],
                ],
                "Dataset median": [4.1, 38.0, 61.0, 65.0, 7.0, 1.0, 0.0],
            }
        )
        st.dataframe(engagement, use_container_width=True, hide_index=True)
        st.caption(
            "Typical values come from the synthetic training data; higher "
            "engagement lowers churn risk, while inactivity and billing friction "
            "raise it."
        )


def render_model_performance() -> None:
    st.header("📊 Model Performance")
    st.caption(
        "Evaluation of the tuned model (class weights, threshold 0.44) on the "
        "untouched 1,000-student test set, plus the Task 3 strategy comparison."
    )

    metrics = load_json(IMBALANCE_METRICS_PATH)
    baseline = load_json(BASELINE_METRICS_PATH)

    if metrics is None:
        st.warning(
            "`reports/imbalance_metrics.json` not found — run "
            "`python src/handle_imbalance.py` and commit the reports."
        )
        return

    final = metrics["final_test_evaluation"]
    at_default = final["at_default_threshold"]
    at_chosen = final["at_chosen_threshold"]

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Recall (churned)", f"{at_chosen['recall_churn']:.1%}")
    c2.metric("Precision (churned)", f"{at_chosen['precision_churn']:.1%}")
    c3.metric("F1 (churned)", f"{at_chosen['f1_churn']:.1%}")
    c4.metric("ROC-AUC", f"{at_chosen['roc_auc']:.1%}")

    st.subheader("Default 0.50 vs tuned threshold (test set)")
    comparison = pd.DataFrame(
        {
            "Metric": [
                "Recall (churned)",
                "Precision (churned)",
                "F1 (churned)",
                "F2 (churned)",
                "Accuracy",
                "Churners caught",
            ],
            "Default 0.50": [
                at_default["recall_churn"],
                at_default["precision_churn"],
                at_default["f1_churn"],
                at_default["f2_churn"],
                at_default["accuracy"],
                f"{at_default['confusion_matrix'][1][1]} / 200",
            ],
            f"Tuned {at_chosen['threshold']:.2f}": [
                at_chosen["recall_churn"],
                at_chosen["precision_churn"],
                at_chosen["f1_churn"],
                at_chosen["f2_churn"],
                at_chosen["accuracy"],
                f"{at_chosen['confusion_matrix'][1][1]} / 200",
            ],
        }
    )
    st.table(comparison)

    st.subheader("Imbalance-handling strategies (test set, threshold 0.50)")
    strategies = metrics["strategies_test_at_default_threshold"]
    strat_df = pd.DataFrame(strategies).T.reset_index().rename(columns={"index": "Strategy"})
    st.dataframe(strat_df, use_container_width=True, hide_index=True)

    if baseline is not None:
        st.subheader("Task 2 baseline (before imbalance handling)")
        bl = baseline["logistic_regression_baseline"]
        st.caption(
            f"Recall {bl['recall_churn']:.4f} • Precision {bl['precision_churn']:.4f} "
            f"• F1 {bl['f1_churn']:.4f} — the tuned model catches "
            f"{at_chosen['confusion_matrix'][1][1]} of 200 churners vs "
            f"{bl['confusion_matrix'][1][1]} of 200 at this stage."
        )

    st.subheader("Reports & figures")
    for name, path in [
        ("Evaluation report", IMBALANCE_METRICS_PATH.parent / "imbalance_evaluation.md"),
        ("Metrics JSON", IMBALANCE_METRICS_PATH),
        ("Strategy comparison chart", FIGURES_DIR / "imbalance_strategy_comparison.png"),
        ("Threshold tuning curves", FIGURES_DIR / "threshold_tuning_curves.png"),
        ("Confusion matrices", FIGURES_DIR / "threshold_confusion_matrices.png"),
    ]:
        if path.exists():
            st.markdown(f"- `{path}`")
        else:
            st.markdown(f"- `{path}` *(not committed)*")
    if (FIGURES_DIR / "threshold_tuning_curves.png").exists():
        st.image(str(FIGURES_DIR / "threshold_tuning_curves.png"), use_container_width=True)


def render_model_card() -> None:
    st.header("🗂️ Model Card")
    if MODEL_CARD_PATH.exists():
        st.markdown(MODEL_CARD_PATH.read_text(encoding="utf-8"), unsafe_allow_html=False)
    else:
        st.warning("`MODEL_CARD.md` not found at the repository root.")


def main() -> None:
    st.title("🎓 SkillUp Academy — Churn Monitoring Dashboard")
    st.caption(
        "Identify at-risk students early so support staff can intervene. "
        "All data is synthetic; see the model card for limitations."
    )

    api_url, features = render_sidebar()

    tab1, tab2, tab3 = st.tabs(["🎯 Risk Checker", "📊 Model Performance", "🗂️ Model Card"])
    with tab1:
        render_risk_checker(api_url, features)
    with tab2:
        render_model_performance()
    with tab3:
        render_model_card()


if __name__ == "__main__":
    main()