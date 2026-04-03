# Credit default risk: SQL pipeline → models → bank-style validation → decision API

End-to-end credit-risk project on **Home Credit Default Risk** (307,511 loan applications, 8.07% default rate, 7 relational tables, **58.4M rows**). PostgreSQL feature engineering, a logistic-regression baseline vs. LightGBM, bank-standard validation with inferential statistics, a business decision framing, SHAP adverse-action reason codes, a fairness audit, and a FastAPI scoring service.

![performance](artifacts/figures/model_performance.png)

## Results (held-out test set, n = 92,254)

| Metric | Logistic regression | LightGBM |
|---|---|---|
| AUC (95% bootstrap CI) | 0.7646 [0.759, 0.770] | **0.7846** [0.780, 0.790] |
| KS | 0.396 [0.387, 0.408] | **0.427** [0.417, 0.438] |
| Gini | 0.529 | **0.569** |
| Brier score | 0.0676 | **0.0661** |
| Calibration error (ECE) | **0.0025** | 0.0043 |

**Significance.** DeLong paired test: ΔAUC = +0.0200 (SE 0.0013), **p ≈ 1e-54**. Paired bootstrap (1,000 resamples) gives ΔAUC 95% CI [0.017, 0.022]. The gain is not noise.

**Lift (LightGBM).** The riskiest decile defaults at **30.0%** (3.7× the 8.07% average) and holds 37% of all defaults; the top 3 deciles capture 69%. The safest decile defaults at 0.9%. Predicted PDs track observed rates closely in every decile (calibration plot above).

### Business translation
Policy: approve the lowest-risk X% of applicants. Metric: realised loss on approved dollars = LGD × exposure of approved defaulters ÷ approved exposure, with **LGD assumed at 45%** (an assumption, not in the data) and exposure = loan amount.

| Approval rate | Loss rate, logistic | Loss rate, LightGBM | Reduction (95% CI) |
|---|---|---|---|
| 50% | 1.18% | 1.03% | 12.3% [8.4, 16.4] |
| 60% | 1.44% | 1.30% | 10.0% [6.7, 13.0] |
| **70%** | **1.72%** | **1.57%** | **8.6% [6.2, 11.0]** |
| 80% | 2.06% | 1.93% | 6.3% [4.4, 7.9] |
| 90% | 2.49% | 2.42% | 3.0% [1.8, 4.2] |

Approving everyone loses 3.36% of dollars lent. **At a 70% approval rate, LightGBM cuts expected losses 8.6% versus the logistic baseline**, about **$58.6M less loss on this 92K-applicant test book** (≈$40.0B approved exposure; $686.8M → $628.2M, scales with the LGD assumption). Versus no model, the loss rate falls from 3.36% to 1.57%.

### Explainability (SHAP)
Top drivers: the three external credit scores, average term of prior loans, employment length, loan-to-goods-price, late instalments in the last 12 months, and employer type. `src/scoring.py` turns the top positive SHAP contributions of a declined applicant into adverse-action reason codes:

```
applicant 450349: PD 30.0% → decline
  - Late instalments in the last 12 months increased risk
  - Loan term / repayment structure increased risk
  - Average days late on instalments increased risk
  - Size of repayment increased risk
```

### Fairness audit (LightGBM @ 70% approval)
Gender is **not** a model feature; it is held out for the audit only.

| Group | Approval rate | Adverse-impact ratio | Default rate among approved | Good borrowers wrongly declined | AUC |
|---|---|---|---|---|---|
| Female | 73.2% | 1.00 | 3.3% | 23.8% | 0.784 |
| Male | 63.9% | 0.87 | 4.2% | 32.0% | 0.778 |
| Age <30 | 52.5% | **0.61** | 4.5% | 43.5% | 0.751 |
| Age 30-39 | 63.7% | 0.74 | 3.5% | 32.0% | 0.796 |
| Age 40-49 | 72.1% | 0.84 | 3.5% | 24.8% | 0.785 |
| Age 50-59 | 78.6% | 0.91 | 3.4% | 19.0% | 0.774 |
| Age 60+ | 86.0% | 1.00 | 3.4% | 12.5% | 0.732 |

Gender passes the four-fifths rule (0.87). **Age does not: under-30s have an adverse-impact ratio of 0.61.** Part of this is real: base default rates differ by group (under-30s 11.4% vs. 60+ 4.9%), and default rates among approved applicants are similar across groups (3.3-4.5%), so the score is roughly equally accurate for them. A production model would still need review of age as a feature (ECOA restricts how age may be used), and a search for less-disparate alternatives. This is a screening check, not a legal conclusion.

## Pipeline
```
raw CSVs ─COPY→ PostgreSQL raw.* ─sql/features.sql→ feat.model_table (82 cols) ─→ train.py ─→ evaluate.py / explain.py ─→ api.py
```
- `src/load_data.py`: streams 7 CSVs into Postgres with `COPY`, indexes join keys.
- `sql/features.sql`: joins and aggregates over transaction history: bureau + monthly bureau-balance delinquency, previous applications (refusal rate, recency), instalment payment behaviour (late rate, days late, underpayment, trailing-12-month versions), credit-card utilisation and DPD, POS/cash-loan DPD. Output is one row per applicant.
- `src/train.py`: median-impute + missing indicators + quantile-normal scaling + one-hot for the logistic model (C tuned on validation); LightGBM with early stopping on a validation slice.
- `src/evaluate.py`: AUC/KS/Gini/Brier/ECE, decile lift, 1,000-sample paired bootstrap, DeLong test, loss simulation, fairness audit.
- `src/api.py`: FastAPI. `GET /applicant/{id}` scores straight from the SQL feature table; `POST /score` scores an ad-hoc feature payload (missing values handled natively). Both return PD, approve/decline at the 70%-approval cutoff, and reason codes.

## Reproduce
```bash
# Postgres on :5544 with database `homecredit`; Kaggle CSVs in data/raw/
./run_all.sh
uvicorn api:app --app-dir src --port 8000
curl localhost:8000/applicant/450349
```

## Limitations (read these)
1. **No time-based split.** Home Credit contains no absolute application dates, only days relative to each application, so a true out-of-time split is impossible. I used a stratified random split (70% train/validation, 30% test). The leakage control available is in SQL: every history feature uses only records dated on or before the application. Expect real out-of-time performance to be somewhat lower; a dataset with issue dates (e.g., LendingClub) would allow the proper bank-style backtest.
2. **LGD = 45% is assumed**, and exposure is the requested loan amount. The *percentage* reduction depends little on LGD, but the dollar figure scales linearly with it.
3. Losses are measured only on applicants who were actually approved historically (the usual reject-inference caveat): the dataset has no outcomes for declined applications.
4. Reason codes for sparse API payloads can cite fields that were simply missing; production use needs required-field validation.
5. Tuning was light (3 logistic C values, one LightGBM configuration), and all tuning and early stopping used the validation slice, never the test set.

---

## Regression Theory & Inference (`src/regression_inference.py`)

OLS and logistic inference layer added to the same application dataset.

### OLS: log(loan amount) ~ income + age + employment + bureau scores

| Diagnostic | Result |
|---|---|
| R² / Adj-R² | 0.0579 / 0.0578 |
| Breusch-Pagan heteroskedasticity | LM = 63,186  **p ≈ 0** → HC3 robust SEs used |
| Partial F-test (drop all ext_source cols) | F = 309.86  **p ≈ 0** (bureau scores jointly significant) |
| VIF (max) | 1.57 (days_birth) — no multicollinearity |
| Lasso CV-optimal α | 0.068 |
| Ridge CV-optimal α | 1,000 |
| OLS β_income 95% bootstrap CI | [0.006, 0.927] |

> Breusch-Pagan confirms heteroskedastic residuals (expected for a right-skewed loan-amount distribution). HC3 sandwich SEs are used throughout. The wide bootstrap CI on the income coefficient reflects genuine OLS uncertainty on 99K rows, not a bug — Lasso shrinks income almost to zero (favoring the bureau scores), consistent with the IV table in the WoE project.

### Logistic Wald & Likelihood-Ratio tests

| Test | Statistic | Result |
|---|---|---|
| LR test: drop 3 ext_source cols | χ²(3) = 2,412 | **p ≈ 0** (bureau scores essential) |
| Wald test: ext_source_2 coefficient | χ²(1) = 445 | **p ≈ 0** (β = −0.354, 95% CI [−0.387, −0.320]) |
| McFadden R² (full model) | 0.112 | — |
| AIC full vs restricted | 23,759 vs 26,171 | Full model wins by 2,412 AIC points |

