"""Shallow GBDT members on the shared folds.

Usage:
  python -I src/train_gbdt.py --algo lgb --view te  --leaves 4 --name lgb_te4
  python -I src/train_gbdt.py --algo lgb --view raw --leaves 4 --name lgb_raw4
  python -I src/train_gbdt.py --algo xgb --view te  --depth 2 --name xgb_te_d2
  python -I src/train_gbdt.py --algo cat --view te  --depth 3 --name cat_te_d3
Test predictions = mean of the 5 fold models' test logits (test encodings fitted on that training fold).
"""
import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np

from common import ART, CAT_COLS, N_FOLDS, Timer, auc, fold_indices, load_folds, load_target, save_preds
from data_views import load_view


def fit_lgb(Xa, ya, Xb, yb, Xt, args, seed, init=None):
    """init: optional (init_a, init_b, init_t) logits to boost from (GLM-offset boosting)."""
    import lightgbm as lgb
    params = dict(objective="binary", learning_rate=args.lr, num_leaves=args.leaves, max_depth=-1,
                  min_child_samples=args.min_child, feature_fraction=args.colsample, bagging_fraction=0.8,
                  bagging_freq=1, lambda_l2=args.l2, max_bin=255, num_threads=8, verbose=-1, seed=seed,
                  metric="auc", cat_smooth=10, max_cat_to_onehot=16)
    cats = [c for c in CAT_COLS if c in Xa.columns]
    ia, ib, it_ = init if init is not None else (None, None, 0.0)
    da = lgb.Dataset(Xa, ya, categorical_feature=cats, free_raw_data=True, init_score=ia)
    db = lgb.Dataset(Xb, yb, reference=da, categorical_feature=cats, init_score=ib)
    m = lgb.train(params, da, num_boost_round=args.rounds, valid_sets=[db],
                  callbacks=[lgb.early_stopping(args.es, verbose=False)])
    it = m.best_iteration
    pb = m.predict(Xb, num_iteration=it, raw_score=True) + (0.0 if ib is None else ib)
    pt = m.predict(Xt, num_iteration=it, raw_score=True) + it_
    return pb, pt, it


def fit_xgb(Xa, ya, Xb, yb, Xt, args, seed):
    import xgboost as xgb
    for X in (Xa, Xb, Xt):
        for c in CAT_COLS:
            if c in X.columns:
                X[c] = X[c].astype("category")
    da = xgb.DMatrix(Xa, ya, enable_categorical=True)
    db = xgb.DMatrix(Xb, yb, enable_categorical=True)
    dt = xgb.DMatrix(Xt, enable_categorical=True)
    params = dict(objective="binary:logistic", eval_metric="auc", tree_method="hist", max_depth=args.depth,
                  eta=args.lr, subsample=0.8, colsample_bytree=args.colsample, min_child_weight=args.min_child / 20,
                  reg_lambda=args.l2, nthread=8, seed=seed, max_cat_to_onehot=16)
    m = xgb.train(params, da, args.rounds, evals=[(db, "va")], early_stopping_rounds=args.es, verbose_eval=False)
    rng = (0, m.best_iteration + 1)
    return (m.predict(db, iteration_range=rng, output_margin=True),
            m.predict(dt, iteration_range=rng, output_margin=True), m.best_iteration)


def fit_cat(Xa, ya, Xb, yb, Xt, args, seed):
    from catboost import CatBoostClassifier, Pool
    cats = [c for c in CAT_COLS if c in Xa.columns]
    m = CatBoostClassifier(iterations=args.rounds, learning_rate=args.lr, depth=args.depth, l2_leaf_reg=args.l2,
                           eval_metric="AUC", od_type="Iter", od_wait=args.es, random_seed=seed, thread_count=8,
                           verbose=False, use_best_model=True, border_count=254)
    m.fit(Pool(Xa, ya, cat_features=cats), eval_set=Pool(Xb, yb, cat_features=cats))
    return (m.predict(Pool(Xb, cat_features=cats), prediction_type="RawFormulaVal"),
            m.predict(Pool(Xt, cat_features=cats), prediction_type="RawFormulaVal"), m.get_best_iteration())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--algo", default="lgb", choices=["lgb", "xgb", "cat"])
    ap.add_argument("--view", default="te")
    ap.add_argument("--name", required=True)
    ap.add_argument("--leaves", type=int, default=4)
    ap.add_argument("--depth", type=int, default=2)
    ap.add_argument("--lr", type=float, default=0.03)
    ap.add_argument("--min_child", type=int, default=100)
    ap.add_argument("--colsample", type=float, default=0.5)
    ap.add_argument("--l2", type=float, default=1.0)
    ap.add_argument("--rounds", type=int, default=20000)
    ap.add_argument("--es", type=int, default=300)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--te_seed", type=int, default=0)
    ap.add_argument("--folds", type=int, nargs="+", default=list(range(N_FOLDS)))
    ap.add_argument("--init", default=None, help="GLM name in artifacts/glm to boost from (lgb only)")
    args = ap.parse_args()
    assert args.init is None or args.algo == "lgb", "--init is implemented for lgb only"

    fit = {"lgb": fit_lgb, "xgb": fit_xgb, "cat": fit_cat}[args.algo]
    y = load_target()
    folds = load_folds()
    oof = np.zeros(len(y))
    test = None
    iters, t0 = [], time.time()
    for k in args.folds:
        with Timer(f"{args.name} fold {k}"):
            X, n_tr = load_view(args.view, k, seed=args.te_seed)
            tr_idx, va_idx = fold_indices(folds, k)
            Xt = X.iloc[n_tr:].reset_index(drop=True)
            pv, pt = np.zeros(len(va_idx)), np.zeros(len(Xt))
            kw = {}
            if args.init:
                g = np.load(os.path.join(ART, "glm", f"{args.init}_f{k}.npy")).astype(np.float64)
                kw["init"] = (g[tr_idx], g[va_idx], g[n_tr:])
            for s in args.seeds:
                a, b, it = fit(X.iloc[tr_idx].copy(), y[tr_idx], X.iloc[va_idx].copy(), y[va_idx], Xt.copy(), args, s, **kw)
                pv += a / len(args.seeds)
                pt += b / len(args.seeds)
                iters.append(int(it))
            oof[va_idx] = pv
            test = pt / len(args.folds) if test is None else test + pt / len(args.folds)
            print(f"  fold {k} AUC {auc(y[va_idx], pv):.5f}  iters {iters[-len(args.seeds):]}  n_feat {X.shape[1]}", flush=True)
            del X, Xt
    if len(args.folds) < N_FOLDS:
        m = np.isin(folds, args.folds)
        print(f"partial run, AUC on folds {args.folds}: {auc(y[m], oof[m]):.5f} (not saved)")
        return
    save_preds(args.name, oof, test, y, folds,
               extra={"algo": args.algo, "view": args.view, "args": vars(args), "iters": iters,
                      "minutes": round((time.time() - t0) / 60, 1)})


if __name__ == "__main__":
    main()
