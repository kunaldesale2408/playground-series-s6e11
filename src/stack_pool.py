"""Pooled level-2 stack over every member in preds/ (own + ext_ + imported x_ banks), on rank-logits.

Each member's OOF is mapped to logit(ECDF) over its own OOF values; its test to logit(ECDF) over its own test
values (train and test distributions match, and this removes refit-vs-fold-mean scale shifts). Members are
deduplicated (rank corr >= --dedupe keeps the higher-CV one), then an L2 logistic regression is fit with nested
CV on the shared folds for each C in --C. --select runs greedy forward selection (nested CV on a negative-
subsampled copy for speed, all positives kept), then refits the chosen set on all rows.

Usage:
  python -I src/stack_pool.py --name pool_all --C 0.003 0.01 0.03 0.1
  python -I src/stack_pool.py --name pool_sel --select --C 0.1 --write
  --exclude PREFIX ...   drop members whose name starts with any prefix (e.g. --exclude x_ac__ x_md__)
  --start STACK          continue forward selection from a saved stack's members (kept even if dedupe would drop
                         them); with --only PREFIX ..., only members with those prefixes are new candidates
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression

from common import DATA, N_FOLDS, PREDS, SUBS, auc, list_preds, load_folds, load_preds, load_target, save_preds, sigmoid


def rank_logit(v):
    r = (rankdata(v, method="average") - 0.5) / len(v)
    return np.log(r / (1 - r)).astype(np.float32)


def fit_lr(X, y, C):
    lr = LogisticRegression(C=C, solver="newton-cholesky", max_iter=100, tol=1e-7)
    return lr.fit(X, y)


def nested(O, T, y, folds, C, with_test=True):
    """Standardise on the training folds, fit, score the held-out fold. Test = mean of the 5 meta-models."""
    oof, test = np.zeros(len(y)), np.zeros(T.shape[0]) if T is not None else None
    for k in range(N_FOLDS):
        a, b = folds != k, folds == k
        Oa = O[a]
        mu, sd = Oa.mean(0, dtype=np.float64), Oa.std(0, dtype=np.float64) + 1e-9  # float64 even for float32 O
        del Oa
        m = fit_lr((O[a] - mu) / sd, y[a], C)
        oof[b] = m.decision_function((O[b] - mu) / sd)
        if with_test:
            test += m.decision_function((T - mu) / sd) / N_FOLDS
    return oof, test


def corr_matrix(O, cols, chunk=100_000):
    """Pearson correlation of O[:, cols], accumulated in float64 over row chunks (no full standardised copy)."""
    k, n = len(cols), O.shape[0]
    S, s = np.zeros((k, k)), np.zeros(k)
    for i in range(0, n, chunk):
        X = O[i:i + chunk][:, cols].astype(np.float64)
        S += X.T @ X
        s += X.sum(0)
    mu = s / n
    Cm = S / n - np.outer(mu, mu)
    d = np.sqrt(np.diag(Cm))
    return Cm / np.outer(d, d)


def _score(Os, ys, fs, cols, C):
    return auc(ys, nested(Os[:, cols], None, ys, fs, C, False)[0])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--exclude", nargs="*", default=[])
    ap.add_argument("--dedupe", type=float, default=0.999)
    ap.add_argument("--min_cv", type=float, default=0.940)
    ap.add_argument("--C", type=float, nargs="+", default=[0.01])
    ap.add_argument("--select", action="store_true")
    ap.add_argument("--sub_neg", type=float, default=0.2, help="negative fraction kept during selection")
    ap.add_argument("--max_members", type=int, default=40)
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--start", default=None, help="saved stack whose members seed the forward selection")
    ap.add_argument("--only", nargs="*", default=None, help="candidate prefixes for --start")
    args = ap.parse_args()
    t0 = time.time()

    y, folds = load_target(), load_folds()
    names = [n for n in list_preds() if not n.startswith(("stack", "pool")) and not n.startswith(tuple(args.exclude))]
    cv, O, T = {}, None, None
    for j, n in enumerate(names):
        o, t = load_preds(n)[:2]
        if O is None:  # preallocate float32 (a list + column_stack would hold two copies)
            O = np.empty((len(o), len(names)), np.float32)
            T = np.empty((len(t), len(names)), np.float32)
        cv[n] = auc(y, o)
        O[:, j] = rank_logit(o)
        T[:, j] = rank_logit(t)
    print(f"loaded {len(names)} members in {time.time() - t0:.0f}s")

    # filter weak members, then dedupe by rank correlation (keep the higher-CV member)
    order = sorted(range(len(names)), key=lambda j: -cv[names[j]])
    start = json.load(open(os.path.join(PREDS, f"{args.start}.json")))["members"] if args.start else []
    assert all(m in names for m in start), [m for m in start if m not in names]
    order = [j for j in order if cv[names[j]] >= args.min_cv and names[j] not in start]
    if args.only is not None:
        order = [j for j in order if names[j].startswith(tuple(args.only))]
    order = [names.index(m) for m in start] + order  # start members first, so dedupe never drops them
    Cm = corr_matrix(O, order)
    keep = list(range(len(start)))
    for i in range(len(start), len(order)):
        if all(Cm[i, k] < args.dedupe for k in keep):
            keep.append(i)
    sel_idx = [order[i] for i in keep]
    print(f"{len(order)} members with CV >= {args.min_cv}; {len(sel_idx)} after dedupe at corr {args.dedupe}")
    kn = [names[j] for j in sel_idx]
    O, T = O[:, sel_idx], T[:, sel_idx]  # float32 storage; nested() standardises in float64
    print("top members:", ", ".join(f"{n} {cv[n]:.5f}" for n in kn[:8]))

    if args.select:
        # nested CV on all positives + a fixed random fraction of negatives (AUC is unbiased under neg subsampling)
        rng = np.random.RandomState(0)
        rows = np.where((y == 1) | (rng.rand(len(y)) < args.sub_neg))[0]
        Os, ys, fs = O[rows], y[rows], folds[rows]
        C = args.C[0]
        chosen = list(range(len(start)))
        best = _score(Os, ys, fs, chosen, C) if chosen else -1.0
        if chosen:
            print(f"  start: {args.start} ({len(chosen)} members) sub-nested CV {best:.5f}", flush=True)
        while len(chosen) < args.max_members:
            cand = [j for j in range(len(kn)) if j not in chosen]
            res = Parallel(n_jobs=8)(delayed(_score)(Os, ys, fs, chosen + [j], C) for j in cand)
            res = [(s, j) for s, j in zip(res, cand)]
            s, j = max(res)
            if s <= best + 2e-6:
                break
            best = s
            chosen.append(j)
            print(f"  + {kn[j]:44s} sub-nested CV {s:.5f}  (member CV {cv[kn[j]]:.5f})", flush=True)
        kn = [kn[j] for j in chosen]
        O, T = O[:, chosen], T[:, chosen]

    best = None
    for C in args.C:
        oof, test = nested(O, T, y, folds, C)
        s = auc(y, oof)
        print(f"C={C:<7g} members={len(kn)}  nested CV {s:.5f}  folds "
              f"{[round(auc(y[folds == k], oof[folds == k]), 5) for k in range(N_FOLDS)]}", flush=True)
        if best is None or s > best[0]:
            best = (s, C, oof, test)
    s, C, oof, test = best

    mu, sd = O.mean(0, dtype=np.float64), O.std(0, dtype=np.float64) + 1e-9
    w = fit_lr((O - mu) / sd, y, C).coef_[0]
    wt = pd.Series(w, index=kn).sort_values(key=np.abs, ascending=False)
    print("largest meta weights:\n" + wt.head(15).round(3).to_string())
    man = save_preds(args.name, oof, test, y, folds,
                     extra={"members": kn, "C": C, "rank_logit": True, "weights": wt.round(4).to_dict(),
                            "excluded": args.exclude, "select": args.select, "start": args.start})
    if args.write:
        ids = pd.read_csv(os.path.join(DATA, "test.csv"), usecols=["id"])["id"]
        path = os.path.join(SUBS, f"{args.name}.csv")
        pd.DataFrame({"id": ids, "is_fraud": sigmoid(test)}).to_csv(path, index=False)
        print(f"submission written: {path}  (nested CV {man['cv_auc']:.5f})")
    print(f"done in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
