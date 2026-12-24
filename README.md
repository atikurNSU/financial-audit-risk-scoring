# Security Risk Scoring Framework for Financial Audit Systems

A lightweight, explainable risk-scoring engine. It turns behavioural features of user sessions (or card transactions) into a
**0 to 100 risk score**, assigns a **risk band** (Low, Medium, High, Critical), and explains each score with **SHAP**
in plain English. A Streamlit dashboard lets an analyst upload a CSV and review the ranked, explained results.

```
RiskScore = α · 100 · P(Random Forest)  +  (1 − α) · A(Isolation Forest)        α = 0.7
            supervised                      unsupervised anomaly percentile (0-100)
Bands:  0-30 Low · 31-60 Medium · 61-85 High · 86-100 Critical
```

Everything in the accompanying paper and slides can be reproduced from this repository.

## Quick start

```bash
pip install -r requirements.txt
streamlit run app.py              # dashboard, http://localhost:8501  (press a demo button on the left)
```

A trained audit-log model (`models/risk_model.joblib`) and a trained Credit Card model (`models/creditcard_model.joblib`)
are included, so the dashboard works immediately.

To reproduce all results from scratch (about 5 minutes for the synthetic part; about 30 minutes with both Kaggle datasets on 2 CPU cores):

```bash
bash run_all.sh                                   # synthetic data only
bash run_all.sh path/to/ieee-fraud-detection path/to/creditcard.csv   # + the two Kaggle datasets
mlflow ui --backend-store-uri sqlite:///mlflow.db # browse the 15 logged runs
```

The Kaggle files are not included (licence and size). Download them from
[IEEE-CIS Fraud Detection](https://www.kaggle.com/c/ieee-fraud-detection) and
[Credit Card Fraud](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud).

## Files

| File | What it does |
|---|---|
| `synthetic_audit_logs.py` | Faker/NumPy generator of event-level audit logs: 4 attack scenarios, 4 benign look-alikes, a `--difficulty` stealth knob |
| `features.py` | The 10 proposal features per session (baselines use only earlier sessions, so no look-ahead) |
| `ieee_pipeline.py` | Maps IEEE-CIS onto the same schema (6 of 10 features buildable) |
| `risk_score.py` | Hybrid score, anomaly scaler, bands and recommended actions |
| `train.py` | Production models: Random Forest, Gradient Boosting, Logistic Regression, Decision Tree and Isolation Forest, all saved to `models/risk_model.joblib` for the dashboard (voting + hybrid) |
| `evaluate.py` | Full evaluation: tunes all 5 models on each dataset (GridSearchCV), time-ordered test, threshold selection, hybrid, majority voting, bands, ablation, SHAP, MLflow logging; saves `outputs/eval/*.json` |
| `bootstrap_ci.py` | 95% bootstrap confidence intervals (F1 and ROC-AUC) for every model |
| `plots.py` | ROC and PR curves, confusion matrices, band charts, SHAP charts into `figures/` |
| `explain.py` | SHAP explanations and plain-English labels |
| `app.py` | Streamlit dashboard (audit-log mode and Credit Card mode, detected from the CSV columns) |
| `make_demo_video.py` | Records the captioned dashboard walkthrough with Playwright |
| `validate.py` | Early quick comparison and the difficulty sweep (kept for the record) |
| `demo/` | Unseen synthetic log (different seed and users) and a 3,000-row Credit Card sample |
| `demo_video/dashboard_demo.mp4` | About 80-second walkthrough of the dashboard |
| [`paper/`](paper/Risk_Scoring_Paper_FINAL_IEEE.pdf) | The accompanying research paper (PDF) |
| `figures/` | All paper figures |
| `outputs/eval/` | Raw evaluation results (JSON), confidence intervals and saved test predictions |

## Method in short

* **Split:** time-ordered 80/20 (train on the earlier 80%, test on the last 20%). This deliberately differs from the random split in the proposal, because a random split leaks future behaviour.
* **Tuning:** 5-fold stratified GridSearchCV for Logistic Regression, Decision Tree, Random Forest, Gradient Boosting (F1) and Isolation Forest (ROC-AUC). For the two large Kaggle datasets the search runs on a stratified 150,000-row subsample; the final models are refit on the full training period.
* **Threshold:** the F1-optimal threshold on out-of-fold training predictions, never on the test period. The Isolation Forest alerts on the top (training fraud rate)% most anomalous rows. The hybrid alerts at score ≥ 61.
* **Majority Voting:** all 5 models vote at their own tuned thresholds. If 3 or more say "fraud", the row is flagged. This is compared with the hybrid score and each model alone.
* **Uncertainty:** 500-resample bootstrap on the test rows (sampling noise of one split only).

## Results (held-out last 20% in time; CI = 95% bootstrap)

| Dataset (test set) | Model | F1 [CI] | ROC-AUC |
|---|---|---|---|
| **Synthetic** (9,272 sessions, 588 malicious) | Logistic Regression | 0.827 [0.805, 0.851] | 0.981 |
| | Decision Tree | 0.843 [0.821, 0.867] | 0.944 |
| | Random Forest | 0.882 [0.864, 0.901] | 0.988 |
| | Gradient Boosting | 0.890 [0.872, 0.908] | 0.991 |
| | Isolation Forest | 0.709 [0.680, 0.740] | 0.937 |
| | **Hybrid (RF+IF)** | **0.892** [0.875, 0.910] | 0.972 |
| | **Majority Voting (5)** | 0.881 [0.862, 0.901] | — |
| **IEEE-CIS** (118,108 transactions, 4,064 fraud) | Logistic Regression | 0.201 [0.191, 0.211] | 0.754 |
| | Decision Tree | 0.375 [0.361, 0.390] | 0.777 |
| | Random Forest | 0.378 [0.364, 0.391] | 0.851 |
| | Gradient Boosting | 0.443 [0.430, 0.457] | 0.872 |
| | Isolation Forest | 0.027 [0.023, 0.031] | 0.567 |
| | **Hybrid (RF+IF)** | **0.432** [0.419, 0.446] | 0.827 |
| | **Majority Voting (5)** | 0.404 [0.389, 0.419] | — |
| **Credit Card** (56,746 transactions, **74 fraud**) | Logistic Regression | 0.724 [0.633, 0.797] | 0.987 |
| | Decision Tree | 0.765 [0.672, 0.839] | 0.898 |
| | Random Forest | 0.846 [0.771, 0.902] | 0.973 |
| | Gradient Boosting | 0.779 [0.695, 0.850] | 0.972 |
| | Isolation Forest | 0.000 [0.000, 0.000] | 0.956 |
| | **Hybrid (RF+IF)** | **0.855** [0.777, 0.911] | 0.973 |
| | **Majority Voting (5)** | 0.812 [0.728, 0.876] | — |

Agreement between Hybrid and Majority Voting: 99.7% (synthetic), 98.8% (IEEE), 100.0% (Credit Card).

Share of true positives per band of the hybrid score: Critical band 100% (synthetic), 84% (IEEE-CIS), 100% (Credit Card);
Low band 0.5%, 1.0%, 0.01%.

The dashboard uses the model from `train.py`, which uses a slightly different grid and seed than `evaluate.py`; its numbers
(`models/metrics.json`: RF F1 about 0.88) agree with the table to within a few thousandths. The paper reports the table above.

## Limits (please state them whenever you present these results)

1. **Synthetic results are controlled-scenario results.** The attack scenarios are ours; they show the pipeline recovers them, not how a real bank behaves.
2. **The proposal features are weak on card data.** Only 6 of 10 can be built from IEEE-CIS (2 are proxies). With only those 6, a Random Forest reaches ROC-AUC 0.622, against 0.851 with 10 extra raw Vesta columns.
3. **The Credit Card test period has only 74 frauds.** The intervals are wide; differences between the supervised models are not statistically settled. Its features are anonymised, so SHAP names components (V12, V14, ...) that mean nothing to an analyst.
4. **The hybrid gain over the Random Forest is small** and within the confidence intervals on synthetic and Credit Card data; it is clear only on IEEE-CIS.
5. **The score is a risk index, not a calibrated probability** (balanced class weights inflate the probabilities). Read the per-band share of true positives.
6. **Isolation Forest alert rule vs ranking:** on Credit Card it ranks well (ROC-AUC 0.956) but its top-0.18% alert rule catches no fraud.
7. SHAP explains the Random Forest part only, not the Isolation Forest part.
8. One seed, one time split; no real bank logs, no concept-drift test, no adaptive attacker.

## Input formats for the dashboard

**Audit log:** columns `timestamp, user_id, event_type` (`LOGIN_FAILED | LOGIN_SUCCESS | TRANSACTION | ADMIN_ACTION | LOGOUT`).
Optional: `session_id` (otherwise sessions are rebuilt with a 30-minute gap), `ip_address`, `ip_country`, `registered_country`, `amount`,
and a users file. A table that already contains the 10 feature columns is scored directly.
**Credit Card:** the Kaggle layout `Time, V1..V28, Amount` (optional `Class`, shown only as "Actual", never used as a feature).
Labels in the demo files (`scenario`, `is_malicious`, `Class`) are never used as features.

## The 10 features (per session)

| Feature | Definition |
|---|---|
| failed_login_count | failed logins in a 30-minute window ending at the session's last event |
| login_hour | hour of the session's first event |
| transaction_amount_zscore | largest transaction vs the user's earlier transactions (z-score on log(1+amount); 0 if fewer than 5 prior) |
| transaction_frequency | session transactions per hour ÷ the user's earlier average |
| admin_action_count | admin actions in the session |
| unique_ip_count | distinct IPs in the session |
| session_duration | session minutes ÷ the user's earlier average |
| days_since_last_login | days since the previous successful login |
| weekend_flag | session starts Saturday or Sunday |
| ip_country_mismatch | any event from a country other than the registered one |

## Put it on GitHub

```bash
cd risk_framework
git init && git add . && git commit -m "Security risk scoring framework"
git branch -M main
git remote add origin https://github.com/<your-user>/<your-repo>.git
git push -u origin main
```

`.gitignore` already excludes the raw Kaggle data, `mlruns/`, `mlflow.db` and the large derived CSVs.
`models/*.joblib` (16 MB and about 4 MB) are small enough to commit. Licence: MIT (`LICENSE`; replace "The authors" with your name).
