"""Our TabM (pytabkit 1.8.0) for S6E11 on digit keys, per-value target encodings and value counts.

Different from busyaprime's public TabM (yekenot's RealMLP features): here every numeric value is also split into its
digits exactly as written in the CSV (the generator wrote values as GPT-2 tokens, so digit positions carry signal),
low-cardinality numerics are also given as exact-value categories, and 21 per-value / per-decimal-part / combo
target encodings are fitted inside each training fold (sklearn TargetEncoder, cross-fitted). Early stopping uses an
inner 10% of the training fold, never the fold being scored.

Folds: StratifiedKFold(5, shuffle=True, random_state=42) on is_fraud (the shared split). Outputs in
/kaggle/working: fold{k}_s{seed}_{oof,idx,test}.npy as they finish, then per complete seed oof_s{seed}.npy /
test_s{seed}.npy, and oof.npy / test.npy / fold_ids.npy (mean log-odds over complete seeds).
Script kernels cannot take env vars: edit CFG. SMOKE=1 runs fold 0, seed 0 for 2 epochs on all rows and prints the
time per epoch.
"""
import glob
import json
import os
import subprocess
import sys
import time

CFG = dict(SMOKE="0", FOLDS="0,1,2,3,4", SEEDS="0,1", BUDGET_H="4.0", EPOCHS="40", PATIENCE="6", BS="1024",
           LR="2e-3", K="32", DROPOUT="0.1", WD="0.0")
OUT = "/kaggle/working" if os.path.isdir("/kaggle/working") else os.path.abspath("tabm_out")

NUM = ["amount_usd", "hours_since_last_txn", "txn_count_last_24h", "distance_from_home_km", "card_age_months",
       "customer_age", "account_balance_usd", "cvv_retry_count", "velocity_score", "time_of_day_hour", "day_of_week",
       "merchant_risk_score", "prior_disputes"]
CAT = ["merchant_category", "card_type", "auth_method", "channel", "device_type", "is_foreign_transaction",
       "is_new_merchant", "used_vpn", "ip_country_mismatch", "billing_shipping_mismatch",
       "is_ai_generated_scam_attempt"]
COMBOS = [("merchant_category", "card_type", "txn_count_last_24h"), ("merchant_category", "customer_age")]


def find_data():
    hits = [p for p in glob.glob("/kaggle/input/**/train.csv", recursive=True) if "s6e11" in p]
    if not hits and os.path.exists(os.path.join("data", "train.csv")):
        hits = [os.path.join("data", "train.csv")]
    assert hits, "competition train.csv not found (attach playground-series-s6e11)"
    d = os.path.dirname(hits[0])
    return os.path.join(d, "train.csv"), os.path.join(d, "test.csv")


def build_features(tr, te):
    """tr, te: DataFrames read with dtype=str. Returns (F, cat_cols, S): F holds the label-free features of all
    rows (train first), S the string sources for target encoding."""
    import numpy as np
    import pandas as pd
    allx = pd.concat([tr[NUM + CAT], te[NUM + CAT]], ignore_index=True)
    cols, cat_cols, S = {}, [], {}

    def add_cat(name, s):
        codes = pd.factorize(s, sort=True)[0].astype(np.int32)
        if codes.max() >= 1:  # drop constants
            cols[name] = codes
            cat_cols.append(name)

    for c in NUM:
        s = allx[c]
        cols[c] = s.astype(np.float64).values.astype(np.float32)
        cols[f"{c}__lcnt"] = np.log1p(s.map(s.value_counts()).values).astype(np.float32)
        parts = s.str.split(".", n=1)
        ip, dp = parts.str[0], parts.str[1].fillna("")
        ni, nd = int(ip.str.len().max()), int(dp.str.len().max())
        ipr, dpl = ip.str.rjust(ni, "x"), dp.str.ljust(nd, "x")
        for p in range(ni):  # place value 10^p (right-aligned); 'x' = no digit there
            add_cat(f"{c}__i{p}", ipr.str[ni - 1 - p])
        for p in range(nd):  # p-th decimal digit
            add_cat(f"{c}__d{p}", dpl.str[p])
        add_cat(f"{c}__il", ip.str.len())
        add_cat(f"{c}__dl", dp.str.len())
        if s.nunique() <= 64:
            add_cat(f"{c}__v", s)
        S[f"{c}__val"] = s
        if nd > 0:
            S[f"{c}__dec"] = dp
    for c in CAT:
        add_cat(c, allx[c])
    for combo in COMBOS:
        S["_".join(combo)] = allx[list(combo)].astype(str).agg("_".join, axis=1)
    F = pd.DataFrame(cols)
    for c in cat_cols:
        F[c] = pd.Categorical(F[c].values, categories=np.arange(F[c].max() + 1))
    return F, cat_cols, pd.DataFrame(S)


def target_encode(S, fit_rows, other_rows, y_fit, seed):
    import numpy as np
    from sklearn.preprocessing import TargetEncoder
    enc = TargetEncoder(target_type="binary", smooth="auto", cv=5, shuffle=True, random_state=seed)
    a = enc.fit_transform(S.iloc[fit_rows], y_fit)
    b = enc.transform(S.iloc[other_rows])

    def lg(p):
        p = np.clip(p, 1e-6, 1 - 1e-6)
        return np.log(p / (1 - p)).astype(np.float32)
    return lg(a), lg(b)


def main():
    import numpy as np
    import pandas as pd
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import StratifiedKFold, train_test_split

    os.makedirs(OUT, exist_ok=True)
    smoke = CFG["SMOKE"] == "1"
    folds_run = [0] if smoke else [int(f) for f in CFG["FOLDS"].split(",")]
    seeds = [0] if smoke else [int(s) for s in CFG["SEEDS"].split(",")]
    epochs = 2 if smoke else int(CFG["EPOCHS"])
    t0 = time.time()

    p_tr, p_te = find_data()
    tr, te = pd.read_csv(p_tr, dtype=str), pd.read_csv(p_te, dtype=str)
    y = tr["is_fraud"].astype(float).astype(np.int64).values
    n, nt = len(tr), len(te)
    folds = np.zeros(n, np.int64)
    for k, (_, b) in enumerate(StratifiedKFold(5, shuffle=True, random_state=42).split(np.zeros(n), y)):
        folds[b] = k
    np.save(os.path.join(OUT, "fold_ids.npy"), folds)
    F, cat_cols, S = build_features(tr, te)
    num_cols = [c for c in F.columns if c not in cat_cols]
    print(f"{n:,} train / {nt:,} test rows; {len(num_cols)} numeric + {len(cat_cols)} categorical features "
          f"(one-hot width {sum(int(F[c].cat.categories.size) for c in cat_cols)}), {S.shape[1]} target encodings; "
          f"{time.time() - t0:.0f}s", flush=True)

    os.environ["TQDM_DISABLE"] = "1"
    import torch
    from pytabkit import TabM_D_Classifier
    print("torch", torch.__version__, "cuda", torch.cuda.is_available(),
          torch.cuda.get_device_name(0) if torch.cuda.is_available() else "", flush=True)

    test_rows = np.arange(n, n + nt)
    per_fold = []
    done = {}
    for seed in seeds:
        for k in folds_run:
            el = time.time() - t0
            if per_fold and (el + 1.15 * max(per_fold)) / 3600 > float(CFG["BUDGET_H"]):
                print(f"seed {seed} fold {k}: skipped (time budget {CFG['BUDGET_H']} h)", flush=True)
                continue
            ts = time.time()
            tr_rows, va_rows = np.where(folds != k)[0], np.where(folds == k)[0]
            fit_rows, es_rows = train_test_split(tr_rows, test_size=0.1, stratify=y[tr_rows], random_state=seed)
            other = np.concatenate([es_rows, va_rows, test_rows])
            te_fit, te_other = target_encode(S, fit_rows, other, y[fit_rows], seed)
            te_names = [f"te__{c}" for c in S.columns]

            def X_of(rows, T):
                X = F.iloc[rows].reset_index(drop=True)
                return pd.concat([X, pd.DataFrame(T, columns=te_names)], axis=1)
            X_fit = X_of(fit_rows, te_fit)
            ne, nv = len(es_rows), len(va_rows)
            X_es, X_va, X_te = X_of(es_rows, te_other[:ne]), X_of(va_rows, te_other[ne:ne + nv]), X_of(test_rows, te_other[ne + nv:])
            m = TabM_D_Classifier(device="cuda" if torch.cuda.is_available() else "cpu", random_state=seed,
                                  verbosity=1, arch_type="tabm", tabm_k=int(CFG["K"]), num_emb_type="pwl",
                                  num_emb_n_bins=48, d_embedding=16, d_block=512, n_blocks="auto",
                                  dropout=float(CFG["DROPOUT"]), lr=float(CFG["LR"]), weight_decay=float(CFG["WD"]),
                                  batch_size=int(CFG["BS"]), n_epochs=epochs, patience=int(CFG["PATIENCE"]),
                                  val_metric_name="1-auc_ovr", gradient_clipping_norm=1.0, tfms=["quantile_tabr"])
            m.fit(X_fit, y[fit_rows], X_es, y[es_rows], cat_col_names=cat_cols)

            def lo(X):
                p = np.clip(m.predict_proba(X)[:, 1].astype(np.float64), 1e-7, 1 - 1e-7)
                return np.log(p / (1 - p)).astype(np.float32)
            o, t = lo(X_va), lo(X_te)
            a = roc_auc_score(y[va_rows], o)
            for nm, v in (("oof", o), ("idx", va_rows), ("test", t)):
                np.save(os.path.join(OUT, f"fold{k}_s{seed}_{nm}.npy"), v)
            per_fold.append(time.time() - ts)
            done.setdefault(seed, {})[k] = (va_rows, o, t)
            print(f"seed {seed} fold {k}: AUC {a:.5f}  inner-val AUC {roc_auc_score(y[es_rows], lo(X_es)):.5f}  "
                  f"{per_fold[-1] / 60:.1f} min (total {(time.time() - t0) / 60:.0f} min)", flush=True)
            if smoke:
                print(f"SMOKE: {epochs} epochs in {per_fold[-1] / 60:.1f} min -> about "
                      f"{per_fold[-1] / epochs / 60:.2f} min per epoch incl. setup", flush=True)
            del m
            torch.cuda.empty_cache()

    complete = [s for s in seeds if len(done.get(s, {})) == 5]
    for s in complete:
        oof, test = np.zeros(n, np.float32), np.zeros(nt, np.float64)
        for k, (rows, o, t) in done[s].items():
            oof[rows] = o
            test += t / 5
        np.save(os.path.join(OUT, f"oof_s{s}.npy"), oof)
        np.save(os.path.join(OUT, f"test_s{s}.npy"), test.astype(np.float32))
        print(f"seed {s}: OOF AUC {roc_auc_score(y, oof):.5f}", flush=True)
    if complete:
        oof = np.mean([np.load(os.path.join(OUT, f"oof_s{s}.npy")) for s in complete], 0)
        test = np.mean([np.load(os.path.join(OUT, f"test_s{s}.npy")) for s in complete], 0)
        np.save(os.path.join(OUT, "oof.npy"), oof.astype(np.float32))
        np.save(os.path.join(OUT, "test.npy"), test.astype(np.float32))
        print(f"mean of {len(complete)} seed(s): OOF AUC {roc_auc_score(y, oof):.5f}", flush=True)
    json.dump({"cfg": CFG, "complete_seeds": complete, "minutes": (time.time() - t0) / 60},
              open(os.path.join(OUT, "run.json"), "w"))
    print(f"done in {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    if os.path.isdir("/kaggle/working"):
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "pytabkit==1.8.0"], check=True)
    main()
