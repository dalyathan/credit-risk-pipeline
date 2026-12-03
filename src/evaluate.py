"""Bank-style evaluation: AUC/KS/lift/calibration, bootstrap CIs, DeLong test,
business decision at fixed approval rate, fairness audit."""
import json
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats
from sklearn.metrics import roc_auc_score, roc_curve, brier_score_loss
from common import ROOT, SEED

LGD = 0.45                      # ASSUMPTION: loss given default (typical unsecured consumer credit)
APPROVAL_RATES = [0.5, 0.6, 0.7, 0.8, 0.9]
B = 1000
df = pd.read_parquet(ROOT / "artifacts" / "test_scores.parquet").reset_index(drop=True)
y = df.target.values; M = {"Logistic regression": df.p_logreg.values, "LightGBM": df.p_lgbm.values}
FIG = ROOT / "artifacts" / "figures"; FIG.mkdir(parents=True, exist_ok=True)

def ks(y, p):
    fpr, tpr, _ = roc_curve(y, p); return float(np.max(tpr - fpr))

def decile_table(y, p, n=10):
    d = pd.DataFrame({"y": y, "p": p}); d["decile"] = pd.qcut(d.p.rank(method="first", ascending=False), n, labels=range(1, n + 1))
    t = d.groupby("decile", observed=True).agg(n=("y", "size"), bads=("y", "sum"), avg_pred=("p", "mean"), bad_rate=("y", "mean"))
    t["lift"] = t.bad_rate / y.mean(); t["cum_capture"] = t.bads.cumsum() / t.bads.sum()
    return t.reset_index()

def ece(y, p, bins=10):
    d = pd.DataFrame({"y": y, "p": p}); d["b"] = pd.qcut(d.p, bins, duplicates="drop")
    g = d.groupby("b", observed=True).agg(n=("y", "size"), py=("y", "mean"), pp=("p", "mean"))
    return float((g.n / g.n.sum() * (g.py - g.pp).abs()).sum())

def loss_at_approval(y, p, amt, rate):
    """Approve the lowest-risk `rate` share. Realised loss = LGD * exposure of approved defaulters."""
    k = int(rate * len(y)); idx = np.argsort(p, kind="stable")[:k]
    return (LGD * amt[idx] * y[idx]).sum() / amt[idx].sum(), y[idx].mean()   # loss rate on approved $, bad rate

# ---------- DeLong test (paired AUC difference) ----------
def _midrank(x):
    o = np.argsort(x); z = x[o]; n = len(x); out = np.zeros(n); i = 0
    while i < n:
        j = i
        while j < n and z[j] == z[i]: j += 1
        out[o[i:j]] = 0.5 * (i + j - 1) + 1; i = j
    return out
def delong(y, p1, p2):
    pos = y == 1; m, n = pos.sum(), (~pos).sum(); V10, V01, aucs = [], [], []
    for p in (p1, p2):
        tx, ty, tz = _midrank(p[pos]), _midrank(p[~pos]), _midrank(p)
        aucs.append(tz[pos].sum() / (m * n) - (m + 1) / (2 * n))
        V10.append((tz[pos] - tx) / n); V01.append(1 - (tz[~pos] - ty) / m)
    S = np.cov(np.array(V10)) / m + np.cov(np.array(V01)) / n
    diff = aucs[1] - aucs[0]; se = np.sqrt(S[0, 0] + S[1, 1] - 2 * S[0, 1])
    return aucs, diff, se, 2 * stats.norm.sf(abs(diff / se))

# ---------- point estimates ----------
res = {"n_test": int(len(y)), "bad_rate": float(y.mean()), "LGD_assumption": LGD, "models": {}}
for k, p in M.items():
    res["models"][k] = {"auc": roc_auc_score(y, p), "ks": ks(y, p), "gini": 2 * roc_auc_score(y, p) - 1,
                        "brier": brier_score_loss(y, p), "ece": ece(y, p), "mean_pred": float(p.mean())}

# ---------- bootstrap (paired: same resamples for both models) ----------
rng = np.random.default_rng(SEED); amt = df.amt_credit.values
boot = {k: {"auc": [], "ks": [], **{f"loss@{r}": [] for r in APPROVAL_RATES}} for k in M}
for _ in range(B):
    i = rng.integers(0, len(y), len(y)); yb, ab = y[i], amt[i]
    for k, p in M.items():
        pb = p[i]; boot[k]["auc"].append(roc_auc_score(yb, pb)); boot[k]["ks"].append(ks(yb, pb))
        for r in APPROVAL_RATES: boot[k][f"loss@{r}"].append(loss_at_approval(yb, pb, ab, r)[0])
ci = lambda a: [float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))]
for k in M:
    res["models"][k]["auc_ci"] = ci(boot[k]["auc"]); res["models"][k]["ks_ci"] = ci(boot[k]["ks"])
a1, a2 = np.array(boot["Logistic regression"]["auc"]), np.array(boot["LightGBM"]["auc"])
res["auc_diff_boot"] = {"mean": float((a2 - a1).mean()), "ci": ci(a2 - a1)}
aucs, diff, se, pval = delong(y, M["Logistic regression"], M["LightGBM"])
res["delong"] = {"auc_lr": aucs[0], "auc_lgbm": aucs[1], "diff": diff, "se": se, "p_value": pval}

# ---------- business decision ----------
biz = []
for r in APPROVAL_RATES:
    row = {"approval_rate": r}
    for k, p in M.items():
        lr_, br = loss_at_approval(y, p, amt, r); row[k] = {"loss_rate": lr_, "bad_rate": br,
                                                          "loss_ci": ci(boot[k][f"loss@{r}"])}
    base, new = row["Logistic regression"]["loss_rate"], row["LightGBM"]["loss_rate"]
    red = (np.array(boot["Logistic regression"][f"loss@{r}"]) - np.array(boot["LightGBM"][f"loss@{r}"])) / np.array(boot["Logistic regression"][f"loss@{r}"])
    row["loss_reduction"] = (base - new) / base; row["loss_reduction_ci"] = ci(red)
    # no-model reference: approve a random r share
    row["no_model_loss_rate"] = LGD * (amt * y).sum() / amt.sum()
    biz.append(row)
res["business"] = biz
# dollars at 70%
k70 = int(0.7 * len(y)); tot = {}
for k, p in M.items():
    idx = np.argsort(p, kind="stable")[:k70]; tot[k] = float((LGD * amt[idx] * y[idx]).sum())
res["dollars_70"] = {"loss_lr": tot["Logistic regression"], "loss_lgbm": tot["LightGBM"],
                     "saved": tot["Logistic regression"] - tot["LightGBM"], "approved_exposure": float(amt[np.argsort(M['LightGBM'], kind='stable')[:k70]].sum())}

# ---------- fairness audit @ 70% approval (LightGBM) ----------
def fairness(group, name, p=M["LightGBM"], rate=0.7):
    thr = np.sort(p)[int(rate * len(p)) - 1]; appr = p <= thr; rows = []
    for g in sorted(group.dropna().unique()):
        m = (group == g).values
        if m.sum() < 500 or y[m].sum() < 30: continue
        rows.append({"group": str(g), "n": int(m.sum()), "base_default_rate": float(y[m].mean()),
                     "approval_rate": float(appr[m].mean()),
                     "default_rate_among_approved": float(y[m & appr].mean()),
                     "approval_rate_of_good_borrowers": float(appr[m & (y == 0)].mean()),   # equal opportunity
                     "wrongly_declined_good_rate": float((~appr)[m & (y == 0)].mean()),
                     "auc": float(roc_auc_score(y[m], p[m]))})
    t = pd.DataFrame(rows); ref = t.approval_rate.max(); t["adverse_impact_ratio"] = t.approval_rate / ref
    return t
gender = df.code_gender.replace({"XNA": np.nan})
age = pd.cut(df.age_years, [0, 30, 40, 50, 60, 100], labels=["<30", "30-39", "40-49", "50-59", "60+"])
fg, fa = fairness(gender, "gender"), fairness(age, "age")
res["fairness_gender"] = fg.to_dict("records"); res["fairness_age"] = fa.to_dict("records")

# ---------- tables + figures ----------
dec = {k: decile_table(y, p) for k, p in M.items()}
res["deciles"] = {k: v.to_dict("records") for k, v in dec.items()}
json.dump(res, open(ROOT / "artifacts" / "results.json", "w"), indent=1, default=float)

fig, ax = plt.subplots(1, 3, figsize=(16, 4.4)); cols = {"Logistic regression": "#8a8f98", "LightGBM": "#1f6feb"}
for k, p in M.items():
    f, t, _ = roc_curve(y, p); ax[0].plot(f, t, color=cols[k], label=f"{k} (AUC {res['models'][k]['auc']:.3f})")
    d = dec[k]; ax[1].plot(d.decile, d.bad_rate * 100, "o-", color=cols[k], label=k)
    cal = pd.DataFrame({"y": y, "p": p}); cal["b"] = pd.qcut(cal.p, 10, duplicates="drop"); g = cal.groupby("b", observed=True).mean()
    ax[2].plot(g.p * 100, g.y * 100, "o-", color=cols[k], label=k)
ax[0].plot([0, 1], [0, 1], "k:", lw=.8); ax[0].set(xlabel="False positive rate", ylabel="True positive rate", title="ROC (held-out test)"); ax[0].legend(loc="lower right")
ax[1].axhline(y.mean() * 100, color="k", ls=":", lw=.8); ax[1].set(xlabel="Risk decile (1 = riskiest)", ylabel="Observed default rate %", title="Default rate by decile"); ax[1].legend()
mx = max(g.p.max(), g.y.max()) * 100; ax[2].plot([0, mx], [0, mx], "k:", lw=.8); ax[2].set(xlabel="Mean predicted PD %", ylabel="Observed default rate %", title="Calibration (deciles)"); ax[2].legend()
for a in ax: a.spines[["top", "right"]].set_visible(False)
plt.tight_layout(); plt.savefig(FIG / "model_performance.png", dpi=150); plt.close()

# ---------- console summary ----------
for k, v in res["models"].items():
    print(f"{k:20s} AUC {v['auc']:.4f} [{v['auc_ci'][0]:.4f},{v['auc_ci'][1]:.4f}]  KS {v['ks']:.4f} [{v['ks_ci'][0]:.4f},{v['ks_ci'][1]:.4f}]  Brier {v['brier']:.4f}  ECE {v['ece']:.4f}")
print(f"DeLong: dAUC {diff:+.4f}  se {se:.4f}  p={pval:.2e}   bootstrap dAUC CI {res['auc_diff_boot']['ci']}")
print("\nLightGBM deciles:\n", dec["LightGBM"].round(3).to_string(index=False))
print("\nBusiness (loss rate on approved $):")
for r in biz: print(f"  approve {r['approval_rate']:.0%}: LR {r['Logistic regression']['loss_rate']*100:.2f}%  LGBM {r['LightGBM']['loss_rate']*100:.2f}%  reduction {r['loss_reduction']*100:.1f}% CI [{r['loss_reduction_ci'][0]*100:.1f},{r['loss_reduction_ci'][1]*100:.1f}]  (no model {r['no_model_loss_rate']*100:.2f}%)")
print("\n$ at 70%:", {k: round(v) for k, v in res['dollars_70'].items()})
print("\nFairness gender:\n", fg.round(3).to_string(index=False)); print("\nFairness age:\n", fa.round(3).to_string(index=False))
