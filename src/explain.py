"""Global SHAP importance + example adverse-action reason codes."""
import json, numpy as np, pandas as pd, matplotlib, shap
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from common import *
from scoring import Scorer, label

s = Scorer(); df = load_model_table(); _, _, test = split(df)
samp = test.sample(5000, random_state=SEED); X = s.frame(samp.to_dict("records"))
sv = s.explainer.shap_values(X); sv = sv[1] if isinstance(sv, list) else sv
imp = pd.Series(np.abs(sv).mean(0), index=s.cols).sort_values(ascending=False)
top = imp.head(15)[::-1]
fig, ax = plt.subplots(figsize=(7.5, 5.2)); ax.barh([label(f) for f in top.index], top.values, color="#1f6feb")
ax.set(xlabel="Mean |SHAP| (log-odds of default)", title="What drives the LightGBM score"); ax.spines[["top", "right"]].set_visible(False)
plt.tight_layout(); plt.savefig(ROOT / "artifacts" / "figures" / "shap_importance.png", dpi=150); plt.close()
json.dump({f: float(v) for f, v in imp.head(15).items()}, open(ROOT / "artifacts" / "shap_top15.json", "w"), indent=1)

# example declines with reason codes (highest-PD applicants in the sample)
ex = samp.assign(pd_=s.gbm.predict_proba(X)[:, 1]).sort_values("pd_", ascending=False).iloc[[0, 200, 800]]
res = s.score(ex.to_dict("records"))
for r, (_, row) in zip(res, ex.iterrows()):
    print(f"applicant {int(row.sk_id_curr)}: PD {r['pd']:.1%} -> {r['decision']} (actual default={int(row.target)})")
    for c in r["reason_codes"]: print(f"    - {c['reason']}  (value {c['value']}, shap {c['shap']:+})")
print("\nTop-15 global drivers:"); [print(f"  {label(f):45s} {v:.3f}") for f, v in imp.head(15).items()]
