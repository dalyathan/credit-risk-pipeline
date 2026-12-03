"""Train logistic-regression baseline and LightGBM; save scores + models."""
import joblib, numpy as np, pandas as pd, lightgbm as lgb
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, QuantileTransformer
from common import *

df = load_model_table()
num, cat = feature_columns(df)
train, val, test = split(df)
print(f"rows train/val/test = {len(train):,}/{len(val):,}/{len(test):,}  features={len(num)} num + {len(cat)} cat")
print(f"default rate train {train.target.mean():.4f} val {val.target.mean():.4f} test {test.target.mean():.4f}")

# ---- 1. Logistic regression baseline ----
pre = ColumnTransformer([
    ("num", Pipeline([("imp", SimpleImputer(strategy="median", add_indicator=True)),
                      ("q", QuantileTransformer(n_quantiles=200, output_distribution="normal", random_state=SEED))]), num),
    ("cat", Pipeline([("imp", SimpleImputer(strategy="constant", fill_value="MISSING")),
                      ("oh", OneHotEncoder(handle_unknown="ignore", min_frequency=200))]), cat),
])
best = None
for C in [0.003, 0.01, 0.03]:
    lr = Pipeline([("pre", pre), ("clf", LogisticRegression(C=C, max_iter=2000))])
    lr.fit(train[num + cat], train[TARGET])
    auc = roc_auc_score(val[TARGET], lr.predict_proba(val[num + cat])[:, 1])
    print(f"  logreg C={C}: val AUC {auc:.4f}")
    if best is None or auc > best[0]: best = (auc, C, lr)
lr = best[2]; print(f"logreg chosen C={best[1]}")

# ---- 2. LightGBM ----
def prep_lgb(d):
    X = d[num + cat].copy()
    for c in cat: X[c] = pd.Categorical(X[c], categories=sorted(df[c].dropna().unique()))
    return X
Xtr, Xva, Xte = prep_lgb(train), prep_lgb(val), prep_lgb(test)
gbm = lgb.LGBMClassifier(n_estimators=4000, learning_rate=0.03, num_leaves=31, min_child_samples=100,
                         subsample=0.8, subsample_freq=1, colsample_bytree=0.6, reg_lambda=5.0,
                         random_state=SEED, n_jobs=-1, verbose=-1)
gbm.fit(Xtr, train[TARGET], eval_set=[(Xva, val[TARGET])], eval_metric="auc",
        callbacks=[lgb.early_stopping(150, verbose=False)])
print(f"lightgbm best_iter={gbm.best_iteration_}  val AUC {roc_auc_score(val[TARGET], gbm.predict_proba(Xva)[:,1]):.4f}")

# ---- 3. Save held-out test scores (+ protected attr & amounts for later analysis) ----
out = test[[ID, TARGET, PROTECTED, "age_years", "amt_credit", "amt_income_total"]].copy()
out["p_logreg"] = lr.predict_proba(test[num + cat])[:, 1]
out["p_lgbm"] = gbm.predict_proba(Xte)[:, 1]
(ROOT / "artifacts").mkdir(exist_ok=True)
out.to_parquet(ROOT / "artifacts" / "test_scores.parquet")
joblib.dump({"logreg": lr, "lgbm": gbm, "num": num, "cat": cat,
             "cat_levels": {c: sorted(df[c].dropna().unique()) for c in cat}}, ROOT / "artifacts" / "models.joblib")
print(f"TEST AUC  logreg {roc_auc_score(out.target, out.p_logreg):.4f}   lightgbm {roc_auc_score(out.target, out.p_lgbm):.4f}")
