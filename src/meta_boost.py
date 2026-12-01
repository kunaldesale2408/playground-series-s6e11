"""Level-2 'GLM-offset boosting': the linear rank-logit stack is the base score, shallow LightGBM trees fit what it
misses, using the member scores plus row features (is each numeric value present in the original data, how common it
is in train+test). Same idea that makes GLM-boost the best base model, applied one level up.

Honest nesting: for outer fold k the linear stack is fitted on the other 4 folds only, both for the training rows'
init scores (inner 4-fold OOF) and for fold k's init score. Early stopping uses one training fold, never fold k.

Usage: python -I src/meta_boost.py --stack pool_sel2_no_unverified [--write]
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lightgbm as lgb
import numpy as np
import pandas as pd

from common import DATA, N_FOLDS, PREDS, SUBS, auc, load_folds, load_preds, load_target, save_preds, sigmoid
from stack_pool import fit_lr, rank_logit

NUM = ["amount_usd", "hours_since_last_txn", "distance_from_home_km", "account_balance_usd", "velocity_score",
       "merchant_risk_score", "card_age_months", "customer_age", "txn_count_last_24h", "cvv_retry_count",
       "prior_disputes", "time_of_day_hour"]


def row_features():
    tr = pd.read_csv(os.path.join(DATA, "train.csv"), usecols=NUM, dtype=str)
    te = pd.read_csv(os.path.join(DATA, "test.csv"), usecols=NUM, dtype=str)
    og = pd.read_csv(os.path.join(DATA, "original", "credit_card_fraud_2026.csv"), usecols=NUM, dtype=str)
    al = pd.concat([tr, te], ignore_index=True)
    F, names = [], []
    for c in NUM:
        F.append(al[c].isin(set(og[c])).values.astype(np.float32))
        F.append(np.log1p(al[c].map(al[c].value_counts()).values).astype(np.float32))
        names += [f"inorig_{c}", f"lcnt_{c}"]
    F = np.column_stack(F)
    unseen = (F[:, 0::2] == 0).sum(1, keepdims=True).astype(np.float32)
    return np.hstack([F, unseen]), names + ["n_unseen"], len(tr)


def lr_fit_predict(Otr, ytr, Oev_list, C):
    mu, sd = Otr.mean(0, dtype=np.float64), Otr.std(0, dtype=np.float64) + 1e-9
    m = fit_lr((Otr - mu) / sd, ytr, C)
    return [m.decision_function((O - mu) / sd) for O in Oev_list]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stack", default="pool_sel2_no_unverified")
    ap.add_argument("--leaves", type=int, default=4)
    ap.add_argument("--lr", type=float, default=0.02)
    ap.add_argument("--min_leaf", type=int, default=2000)
    ap.add_argument("--write", action="store_true")
    a = ap.parse_args()
    t0 = time.time()
    y, folds = load_target(), load_folds()
    man = json.load(open(os.path.join(PREDS, f"{a.stack}.json")))
    mem, C = man["members"], man["C"]
    O = np.empty((len(y), len(mem)), np.float32)
    T = None
    for j, n in enumerate(mem):
        o, t = load_preds(n)[:2]
        if T is None:
            T = np.empty((len(t), len(mem)), np.float32)
        O[:, j], T[:, j] = rank_logit(o), rank_logit(t)
    R, rnames, ntr = row_features()
    Rtr, Rte = R[:ntr], R[ntr:]
    Xtr, Xte = np.hstack([O, Rtr]), np.hstack([T, Rte])
    fnames = [f"m{j}" for j in range(len(mem))] + rnames
    print(f"{len(mem)} members + {len(rnames)} row features; loaded in {time.time() - t0:.0f}s", flush=True)
    params = dict(objective="binary", learning_rate=a.lr, num_leaves=a.leaves, min_data_in_leaf=a.min_leaf,
                  feature_fraction=0.5, bagging_fraction=0.8, bagging_freq=1, lambda_l2=10.0, verbose=-1,
                  num_threads=8, seed=0)
    base_oof, boost_oof = np.zeros(len(y)), np.zeros(len(y))
    test_base, test_boost = np.zeros(len(T)), np.zeros(len(T))
    for k in range(N_FOLDS):
        tr_idx, va_idx = np.where(folds != k)[0], np.where(folds == k)[0]
        # inner OOF of the linear stack on the training folds (fitted without fold k)
        init_tr = np.zeros(len(tr_idx))
        for j in [f for f in range(N_FOLDS) if f != k]:
            fit_rows = tr_idx[folds[tr_idx] != j]
            pred_rows = folds[tr_idx] == j
            init_tr[pred_rows] = lr_fit_predict(O[fit_rows], y[fit_rows], [O[tr_idx[pred_rows]]], C)[0]
        init_va, init_te = lr_fit_predict(O[tr_idx], y[tr_idx], [O[va_idx], T], C)
        base_oof[va_idx] = init_va
        test_base += init_te / N_FOLDS
        # early stopping on one training fold, then refit on all 4 with that many rounds
        es = (k + 1) % N_FOLDS
        fit_m, es_m = folds[tr_idx] != es, folds[tr_idx] == es
        d_fit = lgb.Dataset(Xtr[tr_idx[fit_m]], y[tr_idx[fit_m]], init_score=init_tr[fit_m], free_raw_data=False)
        d_es = lgb.Dataset(Xtr[tr_idx[es_m]], y[tr_idx[es_m]], init_score=init_tr[es_m], reference=d_fit)
        b = lgb.train(params, d_fit, 3000, valid_sets=[d_es], callbacks=[lgb.early_stopping(200, verbose=False)])
        rounds = max(1, int(b.best_iteration * 1.1))
        d_all = lgb.Dataset(Xtr[tr_idx], y[tr_idx], init_score=init_tr)
        b = lgb.train(params, d_all, rounds)
        boost_oof[va_idx] = init_va + b.predict(Xtr[va_idx], raw_score=True)
        test_boost += (init_te + b.predict(Xte, raw_score=True)) / N_FOLDS
        print(f"fold {k}: rounds {rounds:4d}  linear {auc(y[va_idx], init_va):.5f}  +trees {auc(y[va_idx], boost_oof[va_idx]):.5f}"
              f"  ({time.time() - t0:.0f}s)", flush=True)
        if k == 0:
            imp = pd.Series(b.feature_importance("gain"), index=fnames).sort_values(ascending=False)
            print("  top gain:", ", ".join(f"{i} {v:.0f}" for i, v in imp.head(10).items()))
    fb = [auc(y[folds == k], base_oof[folds == k]) for k in range(N_FOLDS)]
    fo = [auc(y[folds == k], boost_oof[folds == k]) for k in range(N_FOLDS)]
    print(f"linear stack (refit inside folds) nested CV {auc(y, base_oof):.5f}")
    print(f"linear + residual trees           nested CV {auc(y, boost_oof):.5f}  delta {(auc(y, boost_oof) - auc(y, base_oof)) * 1e5:+.1f} pts,"
          f" folds up {sum(b2 > b1 for b1, b2 in zip(fb, fo))}/5")
    if a.write:
        nm = f"{a.stack}_mb"
        save_preds(nm, boost_oof, test_boost, y, folds, extra={"base": a.stack, "params": params})
        ids = pd.read_csv(os.path.join(DATA, "test.csv"), usecols=["id"])["id"]
        pd.DataFrame({"id": ids, "is_fraud": sigmoid(test_boost)}).to_csv(os.path.join(SUBS, f"{nm}.csv"), index=False)
        print("written", os.path.join(SUBS, f"{nm}.csv"))
    print(f"done in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
