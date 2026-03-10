"""Scoring + adverse-action reason codes (shared by explain.py and the API)."""
import joblib, numpy as np, pandas as pd, shap
from common import ROOT

LABELS = {
    "ext_source_1": "External credit score 1", "ext_source_2": "External credit score 2",
    "ext_source_3": "External credit score 3", "inst_late_rate": "Share of instalments paid late",
    "inst_avg_days_late": "Average days late on instalments", "inst_max_days_late": "Worst instalment delay",
    "inst_late_rate_12m": "Late instalments in the last 12 months", "inst_underpay_rate": "Instalments paid short",
    "inst_total_shortfall": "Total instalment shortfall", "inst_pay_ratio": "Instalment paid vs. amount due",
    "credit_to_income": "Loan amount relative to income", "annuity_to_income": "Repayment relative to income",
    "credit_to_goods": "Loan amount relative to goods price", "amt_credit": "Requested loan amount",
    "amt_annuity": "Size of repayment", "implied_term": "Loan term / repayment structure",
    "age_years": "Applicant age", "employed_years": "Length of employment",
    "prev_refusal_rate": "Rate of prior refused applications", "prev_n_refused": "Number of prior refused applications",
    "bur_debt_to_credit": "Utilisation of other credit", "bur_sum_debt": "Outstanding debt at other lenders",
    "bur_n_active": "Number of active credit lines", "bur_avg_late_share": "Late payments on other credit lines",
    "bur_worst_status": "Worst delinquency status on other credit", "bur_max_days_overdue": "Days overdue on other credit",
    "cc_avg_utilization": "Credit-card utilisation", "cc_max_dpd": "Credit-card days past due",
    "pos_max_dpd": "Days past due on instalment loans", "pos_dpd_share": "Share of months past due on instalment loans",
    "name_education_type": "Education level", "occupation_type": "Occupation", "name_income_type": "Income type",
    "organization_type": "Employer type", "days_birth": "Applicant age", "days_id_publish": "Time since ID was issued",
    "days_registration": "Time since registration", "days_last_phone_change": "Time since phone number change",
    "region_rating_client_w_city": "Region risk rating", "amt_goods_price": "Price of goods financed",
    "prev_avg_term": "Average term of prior loans", "pos_n_months": "Months of instalment-loan history",
    "prev_avg_credit_to_applied": "Prior credit granted vs. amount requested", "prev_avg_annuity": "Average repayment on prior loans",
    "name_contract_type": "Loan product type", "flag_own_car": "Car ownership", "name_family_status": "Family status",
}
def label(f): return LABELS.get(f, f.replace("_", " ").capitalize())

class Scorer:
    def __init__(self):
        b = joblib.load(ROOT / "artifacts" / "models.joblib")
        self.gbm, self.num, self.cat, self.levels = b["lgbm"], b["num"], b["cat"], b["cat_levels"]
        self.cols = self.num + self.cat
        self.explainer = shap.TreeExplainer(self.gbm)
        scores = pd.read_parquet(ROOT / "artifacts" / "test_scores.parquet")
        self.cutoff_70 = float(scores.p_lgbm.quantile(0.70))      # PD cutoff that approves the safest 70%

    def frame(self, rows):
        X = pd.DataFrame(rows).reindex(columns=self.cols)
        for c in self.num: X[c] = pd.to_numeric(X[c], errors="coerce")
        for c in self.cat: X[c] = pd.Categorical(X[c], categories=self.levels[c])
        return X

    def score(self, rows, k=4):
        X = self.frame(rows); pd_ = self.gbm.predict_proba(X)[:, 1]
        sv = self.explainer.shap_values(X)
        sv = sv[1] if isinstance(sv, list) else sv                  # log-odds contribution toward default
        out = []
        for i in range(len(X)):
            order = np.argsort(-sv[i]); reasons = []
            for j in order[:k]:
                if sv[i][j] <= 0: break
                v = X.iloc[i, j]; reasons.append({"feature": self.cols[j], "reason": label(self.cols[j]) + " increased risk",
                                                  "value": None if pd.isna(v) else (v if isinstance(v, str) else float(v)),
                                                  "shap": round(float(sv[i][j]), 4)})
            approve = bool(pd_[i] <= self.cutoff_70)
            out.append({"pd": round(float(pd_[i]), 4), "decision": "approve" if approve else "decline",
                        "reason_codes": [] if approve else reasons, "top_risk_drivers": reasons})
        return out
