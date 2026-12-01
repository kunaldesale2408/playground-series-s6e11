"""GLM member: logistic regression on nested TE logits + original priors + flags + numeric splines.

Also writes artifacts/glm/<name>_f{k}.npy: a full-length logit vector for fold k
(training-fold rows = in-sample fit, validation rows = out-of-fold, test rows = fold model),
used as init_score by GLM-offset boosting (train_gbdt.py --init <name>).
Usage: python -I src/train_glm.py --name glm_te [--C 0.5] [--no_splines]
"""
import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import SplineTransformer

from common import ART, N_FOLDS, Timer, auc, fold_indices, load_folds, load_target, save_preds
from data_views import load_view

SPLINE_COLS = ["amount_usd", "hours_since_last_txn", "distance_from_home_km", "account_balance_usd",
               "velocity_score", "merchant_risk_score", "customer_age", "card_age_months"]
LOG_COLS = {"amount_usd", "account_balance_usd", "hours_since_last_txn", "distance_from_home_km"}


def spline_block(k_rows_fit, n_tr):
    raw = pd.read_parquet(os.path.join(ART, "base.parquet"), columns=SPLINE_COLS)
    blocks = []
    for c in SPLINE_COLS:
        x = raw[[c]].values.astype(np.float64)
        if c in LOG_COLS:
            x = np.log1p(x)
        st = SplineTransformer(n_knots=10, degree=3, knots="quantile", extrapolation="constant")
        st.fit(x[k_rows_fit])
        blocks.append(st.transform(x).astype(np.float32)[:, 1:])  # drop one column per block (collinear with intercept)
    return np.hstack(blocks)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--C", type=float, default=0.5)
    ap.add_argument("--no_splines", action="store_true")
    ap.add_argument("--te_seed", type=int, default=0)
    args = ap.parse_args()

    y = load_target()
    folds = load_folds()
    os.makedirs(os.path.join(ART, "glm"), exist_ok=True)
    oof = np.zeros(len(y))
    test = None
    t0, n_iters = time.time(), []
    for k in range(N_FOLDS):
        with Timer(f"{args.name} fold {k}"):
            X, n_tr = load_view("glm", k, seed=args.te_seed)
            X = X.values.astype(np.float32)
            tr_idx, va_idx = fold_indices(folds, k)
            if not args.no_splines:
                X = np.hstack([X, spline_block(tr_idx, n_tr)])
            mu, sd = X[tr_idx].mean(0), X[tr_idx].std(0) + 1e-6
            X = (X - mu) / sd
            lr = LogisticRegression(C=args.C, solver="newton-cholesky", max_iter=300, tol=1e-6)
            lr.fit(X[tr_idx], y[tr_idx])
            n_iters.append(int(lr.n_iter_[0]))
            full = lr.decision_function(X).astype(np.float32)
            np.save(os.path.join(ART, "glm", f"{args.name}_f{k}.npy"), full)
            oof[va_idx] = full[va_idx]
            pt = full[n_tr:] / N_FOLDS
            test = pt if test is None else test + pt
            print(f"  fold {k} AUC {auc(y[va_idx], full[va_idx]):.5f}  n_iter {n_iters[-1]}  n_feat {X.shape[1]}", flush=True)
            del X
    save_preds(args.name, oof, test, y, folds,
               extra={"algo": "glm", "args": vars(args), "n_iter": n_iters, "minutes": round((time.time() - t0) / 60, 1)})


if __name__ == "__main__":
    main()
