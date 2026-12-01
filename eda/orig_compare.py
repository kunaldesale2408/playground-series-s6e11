import sys, pandas as pd, numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
import lightgbm as lgb

d = sys.argv[1]
tr = pd.read_csv(f"{d}/train.csv")
te = pd.read_csv(f"{d}/test.csv")
og = pd.read_csv(f"{d}/original/credit_card_fraud_2026.csv")
T = "is_fraud"
feats = [c for c in tr.columns if c not in ("id", T)]
print("orig shape", og.shape, "orig fraud rate", og[T].mean(), "train fraud rate", tr[T].mean())
print("orig nulls", og.isna().sum().sum())

# exact row overlap
key = lambda df: df[feats].astype(str).agg("|".join, axis=1)
ok = set(key(og))
print("train rows identical to an original row:", key(tr).isin(ok).sum())
print("test rows identical to an original row:", key(te).isin(ok).sum())

# univariate AUC in original vs train
rows = []
for c in feats:
    out = []
    for df in (og, tr):
        s = df[c]
        x = s.map(df.groupby(c)[T].mean()) if s.dtype in (object, bool) else s
        a = roc_auc_score(df[T], x)
        out.append(round(max(a, 1 - a), 4))
    rows.append((c, og[c].nunique(), tr[c].nunique(), *out))
print(pd.DataFrame(rows, columns=["feat", "nuniq_og", "nuniq_tr", "auc_og", "auc_tr"]).sort_values("auc_tr", ascending=False).to_string(index=False))

# value sets: synthetic values not present in original
print("\nfraction of train values absent from original value set:")
for c in feats:
    print(f"  {c}: {(~tr[c].isin(set(og[c]))).mean():.4f}")

def prep(df):
    X = df[feats].copy()
    for c in X.columns:
        if X[c].dtype == object:
            X[c] = X[c].astype("category")
        elif X[c].dtype == bool:
            X[c] = X[c].astype(int)
    return X

cats = [c for c in feats if tr[c].dtype == object]
allcat = pd.concat([tr[cats], te[cats], og[cats]])
def prep2(df):
    X = prep(df)
    for c in cats:
        X[c] = pd.Categorical(df[c], categories=sorted(allcat[c].unique()))
    return X

Xtr, ytr = prep2(tr), tr[T].astype(int).values
Xog, yog = prep2(og), og[T].astype(int).values
params = dict(objective="binary", learning_rate=0.05, num_leaves=31, min_child_samples=50,
              subsample=0.8, subsample_freq=1, colsample_bytree=0.7, verbose=-1, n_estimators=3000)

# 1) model trained on original only -> score on train
m = lgb.LGBMClassifier(**{**params, "n_estimators": 300})
m.fit(Xog, yog)
print("\nAUC of orig-only model on synthetic train:", roc_auc_score(ytr, m.predict_proba(Xtr)[:, 1]))

# 2) 5-fold CV on train, with and without original appended
skf = StratifiedKFold(5, shuffle=True, random_state=42)
for use_og in (False, True):
    oof = np.zeros(len(tr))
    its = []
    for f, (a, b) in enumerate(skf.split(Xtr, ytr)):
        Xa, ya = Xtr.iloc[a], ytr[a]
        if use_og:
            Xa = pd.concat([Xa, Xog]); ya = np.concatenate([ya, yog])
        m = lgb.LGBMClassifier(**params)
        m.fit(Xa, ya, eval_set=[(Xtr.iloc[b], ytr[b])], eval_metric="auc",
              callbacks=[lgb.early_stopping(200, verbose=False)])
        oof[b] = m.predict_proba(Xtr.iloc[b])[:, 1]
        its.append(m.best_iteration_)
    print(f"LGBM 5-fold CV AUC (append original={use_og}): {roc_auc_score(ytr, oof):.5f}  iters={its}")
    if not use_og:
        imp = pd.Series(m.booster_.feature_importance("gain"), index=feats).sort_values(ascending=False)
        print("gain importance (last fold):\n", (imp / imp.sum()).round(4).to_string())
