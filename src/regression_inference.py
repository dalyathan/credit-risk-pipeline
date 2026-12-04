"""
Regression theory and inference on the Home Credit application dataset.

1. OLS: log(loan_amount) ~ income + age + employment + ext_sources
   - Coefficient estimates, SEs, t-stats, 95% CIs (HC3 robust)
   - Breusch-Pagan heteroskedasticity test
   - VIF multicollinearity check
   - Partial F-test: restricted (no ext_source) vs full model
2. Regularisation: Ridge vs Lasso path; CV-optimal alpha
3. Logistic inference on default probability:
   - Wald test on ext_source_2 coefficient (bootstrap SE)
   - Likelihood-Ratio test: full vs restricted logit (drop ext_source cols)
   - McFadden R², AIC, BIC
4. Bootstrap CIs (percentile) on OLS slope and logit coefficient
"""
import warnings; warnings.filterwarnings("ignore")
import json
from pathlib import Path
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
import scipy.stats as stats
from sklearn.linear_model import (Ridge, Lasso, RidgeCV, LassoCV,
                                   LogisticRegression)
from sklearn.preprocessing import StandardScaler
import statsmodels.api as sm
from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.stats.diagnostic import het_breuschpagan

ROOT   = Path("~/Documents/credit-risk").expanduser()
CSV    = Path("~/Documents/woe-scorecard/data/raw/application_train.csv").expanduser()
SEED   = 42
rng    = np.random.default_rng(SEED)

# ── 1. Load CSV ───────────────────────────────────────────────────────────────
print("Loading application_train.csv...", flush=True)
raw = pd.read_csv(CSV, low_memory=False)
raw.columns = raw.columns.str.lower()
print(f"  {len(raw):,} rows, {raw.shape[1]} columns")

# OLS features
OLS_FEATS = ["amt_income_total", "days_birth", "days_employed",
             "ext_source_1", "ext_source_2", "ext_source_3",
             "region_rating_client"]
TARGET_OLS = "amt_credit"

ols_df = raw[OLS_FEATS + [TARGET_OLS]].copy()
ols_df["days_employed"] = ols_df["days_employed"].replace(365243, np.nan)
ols_df = ols_df.dropna()
X_raw  = ols_df[OLS_FEATS].values
y_log  = np.log1p(ols_df[TARGET_OLS].values)
sc_ols = StandardScaler()
X_sc   = sc_ols.fit_transform(X_raw)
X_sm   = sm.add_constant(X_sc)

# ── 2. OLS ────────────────────────────────────────────────────────────────────
print(f"Fitting OLS on {len(y_log):,} rows...", flush=True)
ols      = sm.OLS(y_log, X_sm).fit()
ols_hc3  = sm.OLS(y_log, X_sm).fit(cov_type="HC3")

bp_lm, bp_pval, _, _ = het_breuschpagan(ols.resid, X_sm)
print(f"  Breusch-Pagan: LM={bp_lm:.2f} p={bp_pval:.4f} → "
      f"{'heteroskedastic' if bp_pval < 0.05 else 'homoskedastic'}")

vif = pd.DataFrame({
    "feature": ["const"] + OLS_FEATS,
    "VIF": [variance_inflation_factor(X_sm, i) for i in range(X_sm.shape[1])]
})
print("  VIF (non-const):")
print(vif[vif.feature != "const"].to_string(index=False))

# Partial F-test: drop ext_source columns
ext_mask  = [i+1 for i, f in enumerate(OLS_FEATS) if "ext_source" in f]
keep_idx  = [i for i in range(X_sm.shape[1]) if i not in ext_mask]
ols_restr = sm.OLS(y_log, X_sm[:, keep_idx]).fit()
q         = len(ext_mask)
n, k      = X_sm.shape
rss_u = float(np.sum(ols.resid**2))
rss_r = float(np.sum(ols_restr.resid**2))
f_part  = ((rss_r - rss_u) / q) / (rss_u / (n - k))
f_pval  = float(1 - stats.f.cdf(f_part, q, n - k))
print(f"  Partial F (ext_source): F={f_part:.2f} p={f_pval:.4e}")

# ── 3. Ridge / Lasso paths ────────────────────────────────────────────────────
print("Ridge / Lasso...", flush=True)
alphas      = np.logspace(-3, 3, 60)
ridge_cv    = RidgeCV(alphas=alphas, cv=5).fit(X_sc, y_log)
lasso_cv    = LassoCV(alphas=alphas, cv=5, max_iter=5000, random_state=SEED).fit(X_sc, y_log)
lasso_coefs = np.array([Lasso(alpha=a, max_iter=5000).fit(X_sc, y_log).coef_ for a in alphas])
print(f"  Ridge α={ridge_cv.alpha_:.4f}  Lasso α={lasso_cv.alpha_:.4f}")

# ── 4. Logistic Wald & LR tests ───────────────────────────────────────────────
print("Logistic tests...", flush=True)
LOG_FEATS = ["amt_credit","amt_income_total","days_birth","days_employed",
             "ext_source_1","ext_source_2","ext_source_3",
             "region_rating_client","cnt_children"]
df_log = raw[LOG_FEATS + ["target"]].copy()
df_log["days_employed"] = df_log["days_employed"].replace(365243, np.nan)
df_log = df_log.dropna()
X_log  = StandardScaler().fit_transform(df_log[LOG_FEATS].values)
y_log2 = df_log["target"].values

samp = min(50000, len(y_log2))
Xs, ys = X_log[:samp], y_log2[:samp]

lr_full  = LogisticRegression(C=0.1, max_iter=1000, random_state=SEED).fit(Xs, ys)

ext_idx  = [i for i, f in enumerate(LOG_FEATS) if "ext_source" in f]
keep_log = [i for i in range(len(LOG_FEATS)) if i not in ext_idx]
lr_restr = LogisticRegression(C=0.1, max_iter=1000, random_state=SEED).fit(Xs[:, keep_log], ys)

def ll(m, X, y):
    p = np.clip(m.predict_proba(X)[:, 1], 1e-9, 1-1e-9)
    return float(np.sum(y*np.log(p) + (1-y)*np.log(1-p)))

ll_full  = ll(lr_full,  Xs, ys)
ll_restr = ll(lr_restr, Xs[:, keep_log], ys)
ll_null  = float(ys.sum()*np.log(ys.mean()) + (1-ys).sum()*np.log(1-ys.mean()))

lr_stat = 2*(ll_full - ll_restr)
lr_pval = float(1 - stats.chi2.cdf(lr_stat, len(ext_idx)))
mcf_r2  = 1 - ll_full/ll_null
aic     = -2*ll_full  + 2*(len(LOG_FEATS)+1)
bic     = -2*ll_full  + np.log(samp)*(len(LOG_FEATS)+1)
print(f"  LR test: χ²({len(ext_idx)})={lr_stat:.2f} p={lr_pval:.4e}")
print(f"  McFadden R²={mcf_r2:.4f}  AIC={aic:.0f}  BIC={bic:.0f}")

# Wald test on ext_source_2 (bootstrap SE)
ex2i = [i for i,f in enumerate(LOG_FEATS) if f=="ext_source_2"][0]
B = 500
boot_coefs = []
for _ in range(B):
    idx = rng.integers(0, samp, samp)
    m   = LogisticRegression(C=0.1, max_iter=300, random_state=42)
    m.fit(Xs[idx], ys[idx])
    boot_coefs.append(float(m.coef_[0][ex2i]))
wald_coef = float(lr_full.coef_[0][ex2i])
wald_se   = float(np.std(boot_coefs))
wald_stat = (wald_coef/wald_se)**2
wald_pval = float(1 - stats.chi2.cdf(wald_stat, 1))
logit_ci  = [float(np.percentile(boot_coefs, 2.5)), float(np.percentile(boot_coefs, 97.5))]
print(f"  Wald (ext_source_2): β={wald_coef:.4f} SE={wald_se:.4f} χ²={wald_stat:.2f} p={wald_pval:.4e}")

# Bootstrap CI on OLS income coefficient
boot_ols = []
n_b = min(30000, len(y_log))
Xb, yb = X_sm[:n_b], y_log[:n_b]
for _ in range(B):
    idx = rng.integers(0, n_b, n_b)
    boot_ols.append(float(sm.OLS(yb[idx], Xb[idx]).fit().params[1]))
ols_ci = [float(np.percentile(boot_ols, 2.5)), float(np.percentile(boot_ols, 97.5))]
print(f"  OLS β_income 95% CI: [{ols_ci[0]:.4f}, {ols_ci[1]:.4f}]")

# ── 5. Figures ────────────────────────────────────────────────────────────────
ROOT.joinpath("artifacts/figures").mkdir(parents=True, exist_ok=True)
fig, axes = plt.subplots(2, 2, figsize=(14, 10))

ax = axes[0,0]
ax.scatter(ols_hc3.fittedvalues, ols_hc3.resid, alpha=0.05, s=1, color="#1f6feb")
ax.axhline(0, color="red", lw=1)
ax.set(xlabel="Fitted log(credit)", ylabel="Residual",
       title="OLS residuals vs fitted (HC3 robust)")
ax.spines[["top","right"]].set_visible(False)

ax = axes[0,1]
(osm, osr), (sl, ic, _) = stats.probplot(ols.resid)
ax.scatter(osm, osr, alpha=0.05, s=1, color="#1f6feb")
ax.plot(osm, sl*np.array(osm)+ic, color="red", lw=1.5)
ax.set(xlabel="Theoretical quantiles", ylabel="Sample quantiles",
       title="Normal Q-Q plot of OLS residuals")
ax.spines[["top","right"]].set_visible(False)

ax = axes[1,0]
for i, name in enumerate(OLS_FEATS):
    ax.plot(np.log10(alphas), lasso_coefs[:, i], lw=1.5, label=name.replace("_"," "))
ax.axvline(np.log10(lasso_cv.alpha_), color="black", ls="--", lw=1, label="CV α")
ax.set(xlabel="log₁₀(α)", ylabel="Lasso coefficient", title="Lasso regularisation path")
ax.legend(fontsize=7, ncol=2); ax.spines[["top","right"]].set_visible(False)

ax = axes[1,1]
ax.hist(boot_ols, bins=40, color="#1f6feb", alpha=0.7, edgecolor="white")
ax.axvline(ols_ci[0], color="red", ls="--", lw=1.5, label="95% CI")
ax.axvline(ols_ci[1], color="red", ls="--", lw=1.5)
ax.axvline(float(ols_hc3.params[1]), color="orange", lw=2, label="OLS estimate")
ax.set(xlabel="β (income → log credit)", ylabel="Bootstrap count",
       title="Bootstrap CI: OLS income coefficient")
ax.legend(fontsize=9); ax.spines[["top","right"]].set_visible(False)

plt.tight_layout()
plt.savefig(ROOT/"artifacts/figures/regression_inference.png", dpi=150)
plt.close()
print("Figure saved.")

# ── 6. Persist ────────────────────────────────────────────────────────────────
res = {
    "ols": {
        "n": int(len(y_log)), "r_squared": float(ols.rsquared),
        "adj_r_squared": float(ols.rsquared_adj),
        "breusch_pagan": {"lm": float(bp_lm), "p_value": float(bp_pval)},
        "partial_f_ext_sources": {"F": float(f_part), "p_value": float(f_pval)},
        "ols_income_ci_bootstrap": ols_ci,
        "ridge_alpha": float(ridge_cv.alpha_),
        "lasso_alpha": float(lasso_cv.alpha_),
        "vif": vif.to_dict("records"),
    },
    "logistic": {
        "lr_test_ext_sources": {"chi2": float(lr_stat), "df": len(ext_idx), "p_value": float(lr_pval)},
        "wald_ext_source_2": {"coef": float(wald_coef), "se": float(wald_se),
                              "chi2": float(wald_stat), "p_value": float(wald_pval)},
        "mcfadden_r2": float(mcf_r2), "aic": float(aic), "bic": float(bic),
        "logit_ext_source_2_ci": logit_ci,
    }
}
rp = ROOT/"artifacts/results.json"
existing = json.load(open(rp)) if rp.exists() else {}
existing["regression_inference"] = res
json.dump(existing, open(rp,"w"), indent=1, default=float)

print("\n=== Regression & Inference Summary ===")
print(f"OLS: R²={ols.rsquared:.4f} Adj-R²={ols.rsquared_adj:.4f}")
print(f"Breusch-Pagan: LM={bp_lm:.2f} p={bp_pval:.4f}")
print(f"Partial F (ext_sources): F={f_part:.2f} p={f_pval:.4e}")
print(f"Ridge α={ridge_cv.alpha_:.4f}  Lasso α={lasso_cv.alpha_:.4f}")
print(f"LR test ext_sources: χ²={lr_stat:.2f} p={lr_pval:.4e}")
print(f"McFadden R²={mcf_r2:.4f}  AIC={aic:.0f}  BIC={bic:.0f}")
print(f"OLS β_income CI: {ols_ci}")
