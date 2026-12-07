# Task 3: Class Imbalance Handling & Decision Threshold Tuning

## 1. Problem & Approach

The training set contains **3202 retained vs. 798 churned** students
(**20.0% churn rate**). At the default `0.50` threshold, the Task 2 baseline
missed **126 of 200** churners. Three strategies were trained and compared:

1. **Baseline (No Handling):** plain `LogisticRegression` (reference from Task 2).
2. **Class Weights:** `LogisticRegression(class_weight="balanced")` — misclassifying a churner is penalized
   proportionally to class frequency (churn errors cost 4x), shifting the decision boundary toward recall.
3. **SMOTE Oversampling:** `SMOTE(random_state=42)` inside the built-in `ResamplingPipeline` (equivalent behaviour: resampling happens only inside fit) — synthetic churned-student
   samples are interpolated from minority-class nearest neighbors, balancing the training folds to 50/50.

All three share the identical leakage-free preprocessing (`StandardScaler` + `OneHotEncoder` inside a
`ColumnTransformer`, fit only on training data).

---

## 2. Strategy Comparison — Test Set at Default 0.50 Threshold

| Metric | Baseline (No Handling) | Class Weights | SMOTE |
|---|---:|---:|---:|
| **Accuracy** | 0.8370 | 0.7620 | 0.7530 |
| **Precision (Churned)** | 0.6667 | 0.4424 | 0.4299 |
| **Recall (Churned)** | 0.3700 | 0.7300 | 0.7200 |
| **F1-Score (Churned)** | 0.4759 | 0.5509 | 0.5383 |
| **ROC-AUC** | 0.8356 | 0.8377 | 0.8391 |
| **PR-AUC** | 0.6187 | 0.6202 | 0.6177 |

**Observation:** Class weights and SMOTE dramatically raise recall at `0.50` by shifting the effective
decision boundary, at the cost of precision. Note that **ROC-AUC/PR-AUC barely change** — for Logistic
Regression these strategies mainly move the operating point rather than improve ranking quality. This is
exactly why explicit **threshold tuning** (Section 3) is the more precise tool for selecting the operating
point.

---

## 3. Threshold Tuning Methodology (Leakage-Free)

- **Where:** Tuned on **out-of-fold (OOF) cross-validated probabilities** from a stratified 5-fold CV on the
  *training set only*. The test set was never used for threshold selection — it stays untouched for the
  final honest evaluation (Section 5).
- **Why OOF:** Tuning on the test set would overfit the threshold to test noise and produce inflated metrics.
- **SMOTE safety:** Inside the built-in `ResamplingPipeline` (equivalent behaviour: resampling happens only inside fit), SMOTE is applied only to each CV split's training folds;
  validation folds remain real, unsampled data.
- **Grid:** thresholds `0.05` to `0.95` in steps of `0.01`.
- **Selection rule:** maximize **F2-score** (recall-weighted F-measure, beta=2) subject to
  **Precision >= 0.40** (acceptable precision floor).

### Per-Strategy Tuning Results (OOF, Training Set)

| Strategy | Chosen Threshold | Precision | Recall | F1 | F2 |
|---|---:|---:|---:|---:|---:|
| Baseline (No Handling) | 0.17 | 0.4065 | 0.7957 | 0.5381 | 0.6679 |
| Class Weights | 0.44 | 0.4001 | 0.8008 | 0.5336 | 0.6672 |
| SMOTE | 0.48 | 0.4288 | 0.7732 | 0.5516 | 0.6662 |

**Selected strategy: `class_weights`** (highest OOF F2 at its chosen threshold among the
imbalance-handling strategies). The no-handling baseline is kept as a reference for comparison; per the
task requirement the deployed model must address the imbalance, so selection is constrained to class
weights and SMOTE. Their OOF F2 values are within noise of each other and of the tuned baseline
(Delta < 0.005), confirming that for Logistic Regression the chosen operating point (threshold) matters
more than which imbalance technique is used — the techniques mainly shift the probability distribution,
while the threshold pins down the final precision/recall balance. Thresholds for weighted/SMOTE models
are higher than for the baseline because those models already shift their probabilities upward; the tuned
threshold compensates precisely.

---

## 4. Threshold Trade-Off Table (OOF, Selected Strategy)

| Threshold | Accuracy | Precision (1) | Recall (1) | F1 (1) | F2 (1) |
|---:|---:|---:|---:|---:|---:|
| 0.10 | 0.3493 | 0.2329 | 0.9862 | 0.3768 | 0.5988 |
| 0.20 | 0.4928 | 0.2772 | 0.9599 | 0.4302 | 0.6432 |
| 0.30 | 0.6100 | 0.3282 | 0.9123 | 0.4828 | 0.6728 |
| 0.40 | 0.6917 | 0.3762 | 0.8283 | 0.5174 | 0.6678 |
| **0.44** | **0.7208** | **0.4001** | **0.8008** | **0.5336** | **0.6672** |
| 0.50 | 0.7552 | 0.4346 | 0.7531 | 0.5511 | 0.6568 |
| 0.60 | 0.7967 | 0.4929 | 0.6529 | 0.5617 | 0.6131 |
| 0.70 | 0.8215 | 0.5582 | 0.5050 | 0.5303 | 0.5148 |
| 0.80 | 0.8327 | 0.6418 | 0.3659 | 0.4661 | 0.4003 |
| 0.90 | 0.8227 | 0.7380 | 0.1729 | 0.2802 | 0.2042 |

**Trade-off interpretation (business context):**
- **False Negative (missed churner):** SkillUp Academy loses tuition revenue and reputation — the expensive error.
- **False Positive (false alarm):** a support-staff outreach call/email — the cheap, tolerable error.
- Lowering the threshold **trades precision for recall**: more churners are caught, but support staff spend
  more time on students who were never going to churn.
- The **precision floor of 0.40** keeps interventions workable: at most ~2.5
  outreach efforts per correctly identified at-risk student on average.

---

## 5. Final Honest Evaluation — Untouched Test Set (`Class Weights (balanced)`)

| Metric | Default Threshold 0.50 | Tuned Threshold 0.44 |
|---|---:|---:|
| **Accuracy** | 0.7620 | 0.7270 |
| **Precision (Churned)** | 0.4424 | 0.4057 |
| **Recall (Churned)** | 0.7300 | 0.7850 |
| **F1-Score (Churned)** | 0.5509 | 0.5349 |
| **F2-Score (Churned)** | 0.6460 | 0.6613 |

### Confusion Matrix Comparison (Test Set)
| | Default 0.50 | Tuned 0.44 |
|---|---:|---:|
| **True Negatives** (retained, correctly ignored) | 616 | 570 |
| **False Positives** (retained, flagged for outreach) | 184 | 230 |
| **False Negatives** (churners missed) | 54 | 43 |
| **True Positives** (churners caught) | 146 | 157 |

### Chosen Threshold & Rationale

**Chosen threshold: `0.44`**

- Recall improves from **0.7300 → 0.7850** on unseen
  students: the model now catches **157 of 200 churners** (vs. 146 of 200 at 0.50).
- Precision settles at **0.4057**, i.e. roughly
  2.5 outreach contacts per true at-risk student — an acceptable workload
  for support staff, matching the agreed precision floor.
- F2 (recall-weighted) improves from **0.6460 → 0.6613**,
  confirming the operating point favors catching churners without drowning staff in false alarms.
- **Honest note:** accuracy drops from 0.7620 to 0.7270. This is
  expected and acceptable — in a 20%-churn problem, accuracy is dominated by the majority class, and the
  business goal is early intervention, not raw accuracy.

---

## 6. Methodology & Leakage Notes

1. **Threshold tuned on train OOF only** — the test set was used exactly once, for the final evaluation.
2. **SMOTE inside the resampling pipeline** — resampling happens after preprocessing, only on training folds
   during CV and on the full training set during the final fit; it never touches validation/test data.
3. **SMOTE caveat:** SMOTE interpolates in the preprocessed feature space (scaled numerics + one-hot
   encodings), so synthetic samples can carry fractional one-hot values. The standard `SMOTE` was used for
   this task; `SMOTEN` (nominal-aware) is a documented alternative.
4. **SMOTE implementation:** built-in pure-numpy `SimpleSMOTE` fallback (Chawla et al., 2002) because `imbalanced-learn` was not installed at run time; installing it (`pip install imbalanced-learn`) and rerunning switches to the library version automatically.
5. **Class weights vs. SMOTE:** for Logistic Regression both approaches mainly shift the operating point;
   the explicit threshold tuning in Section 3 is what pins down the final precision/recall balance.
6. **Reproducibility:** fixed `random_state=42` for the split, CV folds, SMOTE sampling, and model fitting.
