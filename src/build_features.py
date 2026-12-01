"""Build the fold-independent feature set (no labels from train are used here).

Outputs (rows = train rows then test rows, n_all = 999,944):
    artifacts/base.parquet   numeric features for models: raw numbers, flags, cat codes, counts,
                             original-data priors, original-LR logit, snap distances
    artifacts/keys.npy       int32 codes (n_all, n_keys): every categorical "key" that build_te.py target-encodes
    artifacts/keys.json      key names
Keys are built from the exact CSV text, because the generator wrote numbers as GPT-2 tokens.
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from common import (ART, BOOL_COLS, CAT_COLS, FEATURES, FLOAT_COLS, NUM_COLS, TARGET, Timer,
                    load_raw, to_logit)

PAIRS = [
    ("auth_method", "cvv_retry_count"),
    ("merchant_category", "auth_method"),
    ("merchant_category", "cvv_retry_count"),
    ("merchant_category", "is_new_merchant"),
    ("auth_method", "is_new_merchant"),
    ("is_foreign_transaction", "ip_country_mismatch"),
    ("used_vpn", "ip_country_mismatch"),
    ("billing_shipping_mismatch", "is_new_merchant"),
    ("channel", "device_type"),
    ("cvv_retry_count", "prior_disputes"),
    ("auth_method", "channel"),
    ("merchant_category", "card_type"),
]


def gpt2_tokens(strings):
    """Map each unique value string to its GPT-2 tokens (value is preceded by a space in GReaT text)."""
    from transformers import GPT2TokenizerFast
    tok = GPT2TokenizerFast.from_pretrained("openai-community/gpt2")
    uniq = pd.unique(strings)
    enc = tok([" " + s for s in uniq], add_special_tokens=False)["input_ids"]
    toks = [[tok.decode([i]) for i in ids] for ids in enc]
    return dict(zip(uniq, toks))


def build_keys(txt):
    """txt: DataFrame of CSV strings. Returns dict name -> string Series."""
    keys = {}
    for c in FEATURES:
        keys[c] = txt[c]
    for c in FLOAT_COLS:
        s = txt[c]
        sp = s.str.split(".", n=1, expand=True)
        ip, dp = sp[0], sp[1].fillna("")
        keys[f"{c}__dec"] = dp                       # decimal text = GPT-2 decimal token ("5" != "50")
        keys[f"{c}__d1"] = dp.str[:1]                # first decimal digit
        keys[f"{c}__ip"] = ip                        # int(x)
        keys[f"{c}__ilen"] = ip.str.len().astype(str) + "_" + dp.str.len().astype(str)
        keys[f"{c}__ilast"] = ip.str[-1:]            # last integer digit
        keys[f"{c}__div10"] = ip.str[:-1].replace("", "0")  # int(x/10)
        if c in ("amount_usd", "hours_since_last_txn", "distance_from_home_km", "account_balance_usd"):
            keys[f"{c}__x10"] = ip + "." + dp.str[:1]   # int(10x)
            keys[f"{c}__d2"] = dp.str[1:2]               # second decimal digit
        if c in ("amount_usd", "account_balance_usd"):
            keys[f"{c}__p1"] = ip.str.len().astype(str) + ":" + ip.str[:1]   # leading digit by magnitude
            keys[f"{c}__p2"] = ip.str.len().astype(str) + ":" + ip.str[:2]
            keys[f"{c}__div100"] = ip.str[:-2].replace("", "0")
        if c == "account_balance_usd":
            keys[f"{c}__p3"] = ip.str.len().astype(str) + ":" + ip.str[:3]
            keys[f"{c}__div1000"] = ip.str[:-3].replace("", "0")
        # GPT-2 token keys
        tmap = gpt2_tokens(s.values)
        toks = s.map(tmap)
        keys[f"{c}__tok0"] = toks.str[0]
        keys[f"{c}__ntok"] = toks.str.len().astype(str)
        keys[f"{c}__tok01"] = toks.str[0] + "|" + toks.str[1].fillna("")
        keys[f"{c}__toklast"] = toks.str[-1]
        keys[f"{c}__tok0_last"] = toks.str[0] + "|" + toks.str[-1]
    for a, b in PAIRS:
        keys[f"{a}*{b}"] = txt[a] + "|" + txt[b]
    keys["merchant_category*mrs_div10"] = txt["merchant_category"] + "|" + keys["merchant_risk_score__div10"]
    keys["merchant_category*vel_div10"] = txt["merchant_category"] + "|" + keys["velocity_score__div10"]
    keys["auth*mrs_div10"] = txt["auth_method"] + "|" + keys["merchant_risk_score__div10"]
    keys["flags6"] = txt[BOOL_COLS].apply(lambda col: col.str[0]).agg("".join, axis=1)
    keys["age*merchant_category"] = txt["customer_age"] + "|" + txt["merchant_category"]
    return keys


def original_lr(og_num, og_y, all_num):
    """Logistic regression fitted on the 20k original rows only -> logit for every train/test row."""
    sc = StandardScaler().fit(og_num)
    lr = LogisticRegression(C=1.0, max_iter=2000).fit(sc.transform(og_num), og_y)
    return lr.decision_function(sc.transform(all_num))


def model_matrix(df):
    X = pd.DataFrame(index=df.index)
    for c in NUM_COLS:
        X[c] = df[c].astype(float)
    for c in ("amount_usd", "account_balance_usd", "hours_since_last_txn", "distance_from_home_km"):
        X["log_" + c] = np.log1p(df[c].astype(float))
    for c in BOOL_COLS:
        X[c] = (df[c] == "True").astype(float)
    for c in CAT_COLS:
        for v in sorted(df[c].unique()):
            X[f"{c}={v}"] = (df[c] == v).astype(float)
    return X


def main():
    with Timer("load"):
        tr, te, og = load_raw(as_text=True)
    n_tr = len(tr)
    txt = pd.concat([tr[FEATURES], te[FEATURES]], ignore_index=True)
    og_txt = og[FEATURES].copy()
    og_y = og[TARGET].astype(int).values

    # ---------- keys ----------
    with Timer("keys"):
        keys = build_keys(txt)
        og_keys = build_keys(og_txt)
    names = list(keys)
    codes = np.empty((len(txt), len(names)), dtype=np.int32)
    for j, n in enumerate(names):
        codes[:, j] = pd.factorize(keys[n])[0]
    np.save(os.path.join(ART, "keys.npy"), codes)
    with open(os.path.join(ART, "keys.json"), "w") as f:
        json.dump(names, f, indent=1)
    print(f"keys: {len(names)}  cardinalities:",
          {n: int(codes[:, j].max() + 1) for j, n in enumerate(names) if codes[:, j].max() > 500})

    # ---------- base numeric features ----------
    base = pd.DataFrame(index=txt.index)
    for c in NUM_COLS:
        base[c] = txt[c].astype(np.float32)
    for c in BOOL_COLS:
        base[c] = (txt[c] == "True").astype(np.float32)
    for c in CAT_COLS:
        base[c] = pd.Categorical(txt[c], categories=sorted(txt[c].unique())).codes.astype(np.int16)
    base["n_flags"] = base[BOOL_COLS].sum(axis=1).astype(np.float32)

    # counts over train+test (unsupervised)
    count_keys = FEATURES + [n for n in names if n.endswith(("__dec", "__x10", "__ip", "__tok0", "__tok01"))]
    for n in count_keys:
        j = names.index(n)
        cnt = np.bincount(codes[:, j])
        base["cnt__" + n] = np.log1p(cnt[codes[:, j]]).astype(np.float32)

    # original priors: smoothed per-value fraud rate in the original (no train labels involved)
    prior = og_y.mean()
    m = 20.0
    for n in names:
        if n in og_keys:
            g = pd.DataFrame({"k": og_keys[n].values, "y": og_y}).groupby("k")["y"].agg(["sum", "count"])
            rate = (g["sum"] + m * prior) / (g["count"] + m)
            mapped = keys[n].map(rate).fillna(prior).values
            base["og__" + n] = to_logit(mapped).astype(np.float32)
    for c in ("account_balance_usd", "amount_usd"):
        base["inog__" + c] = keys[c].isin(set(og_keys[c])).astype(np.float32)
        ov = np.sort(og_txt[c].astype(float).unique())
        x = txt[c].astype(float).values
        pos = np.clip(np.searchsorted(ov, x), 1, len(ov) - 1)
        base["snapd__" + c] = np.minimum(np.abs(x - ov[pos - 1]), np.abs(x - ov[pos])).astype(np.float32)

    # logistic regression on the original only
    og_mm, all_mm = model_matrix(og_txt), model_matrix(txt)
    all_mm = all_mm.reindex(columns=og_mm.columns, fill_value=0.0)
    base["og_lr_logit"] = original_lr(og_mm.values, og_y, all_mm.values).astype(np.float32)

    base.to_parquet(os.path.join(ART, "base.parquet"))
    with open(os.path.join(ART, "meta.json"), "w") as f:
        json.dump({"n_train": n_tr, "n_test": len(te), "n_keys": len(names), "base_cols": list(base.columns)}, f, indent=1)
    print("base:", base.shape, "| og-LR logit AUC on train:",
          round(__import__("sklearn.metrics").metrics.roc_auc_score(tr[TARGET].astype(float), base["og_lr_logit"][:n_tr]), 5))


if __name__ == "__main__":
    main()
