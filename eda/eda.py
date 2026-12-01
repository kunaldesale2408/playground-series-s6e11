import sys, pandas as pd, numpy as np
from sklearn.metrics import roc_auc_score

d = sys.argv[1]
tr = pd.read_csv(f"{d}/train.csv")
te = pd.read_csv(f"{d}/test.csv")
T = "is_fraud"
print("train", tr.shape, "test", te.shape)
print("target mean", tr[T].mean(), "value counts", tr[T].value_counts().to_dict())
print("\nnulls train:\n", tr.isna().sum()[tr.isna().sum() > 0])
print("nulls test:\n", te.isna().sum()[te.isna().sum() > 0])
print("\ndtypes:\n", tr.dtypes.value_counts())

feats = [c for c in tr.columns if c not in ("id", T)]
rows = []
for c in feats:
    s = tr[c]
    nun = s.nunique()
    nun_te = te[c].nunique()
    # univariate AUC
    if s.dtype == object or s.dtype == bool:
        enc = tr.groupby(c)[T].mean()
        x = s.map(enc)
    else:
        x = s
    try:
        auc = roc_auc_score(tr[T], x.fillna(-999))
        auc = max(auc, 1 - auc)
    except Exception:
        auc = np.nan
    # test values not in train
    unseen = (~te[c].isin(set(s.unique()))).mean()
    rows.append((c, str(s.dtype), nun, nun_te, round(auc, 4), round(unseen, 4)))
df = pd.DataFrame(rows, columns=["feat", "dtype", "nuniq_tr", "nuniq_te", "uni_auc", "te_unseen_frac"])
print("\n", df.sort_values("uni_auc", ascending=False).to_string(index=False))

print("\nnumeric describe:")
print(tr[feats].describe().T.to_string())

for c in tr.select_dtypes(include=["object", "bool"]).columns:
    g = tr.groupby(c)[T].agg(["mean", "count"]).sort_values("mean", ascending=False)
    print(f"\n--- {c} ---\n", g.to_string())

# decimals / rounding patterns (synthetic artifacts)
print("\nfloat precision check (fraction of values with >2 decimals):")
for c in tr.select_dtypes(include=["float64"]).columns:
    if c == T:
        continue
    v = tr[c].dropna()
    frac = ((v * 100).round(6) % 1 != 0).mean()
    print(f"  {c}: {frac:.4f}")

# target as float? check unique values
print("\ntarget uniques:", tr[T].unique()[:10])

# duplicates
print("dup feature rows in train:", tr.duplicated(subset=feats).sum())
both = pd.concat([tr[feats], te[feats]])
print("dup feature rows train+test:", both.duplicated().sum())

# adversarial check: simple train vs test distribution on numerics via KS
from scipy.stats import ks_2samp
print("\nKS train vs test:")
for c in tr.select_dtypes(include=["number"]).columns:
    if c in ("id", T):
        continue
    print(f"  {c}: {ks_2samp(tr[c].dropna(), te[c].dropna()).statistic:.4f}")
