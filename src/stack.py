"""Level-2 stack: L2 logistic regression on member logits, scored by nested CV on the shared folds.

The meta-model for fold k is fit on the OOF logits of the other 4 folds and scores fold k, so the
reported CV never uses a fold's own labels. Test = mean of the 5 meta-models applied to test logits.

Usage:
  python -I src/stack.py --name stack_self --members lgb_te4 glm_te ...
  python -I src/stack.py --name stack_all --all              # every member in preds/ (excluding stacks)
  python -I src/stack.py --name stack_sel --all --select     # greedy forward selection by nested CV
  add --no_ext to exclude ext_* members, --write to write a submission CSV
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression

from common import (DATA, N_FOLDS, SUBS, auc, list_preds, load_folds, load_preds, load_target, save_preds,
                    sigmoid)


def nested_lr(O, T, y, folds, C):
    oof = np.zeros(len(y))
    test = np.zeros(T.shape[0])
    for k in range(N_FOLDS):
        a, b = folds != k, folds == k
        mu, sd = O[a].mean(0), O[a].std(0) + 1e-9
        lr = LogisticRegression(C=C, max_iter=2000, tol=1e-8)
        lr.fit((O[a] - mu) / sd, y[a])
        oof[b] = lr.decision_function((O[b] - mu) / sd)
        test += lr.decision_function((T - mu) / sd) / N_FOLDS
    return oof, test


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--members", nargs="*", default=[])
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--no_ext", action="store_true")
    ap.add_argument("--select", action="store_true")
    ap.add_argument("--C", type=float, default=1.0)
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--rank", action="store_true", help="stack on logit-ranks instead of raw logits")
    args = ap.parse_args()

    y, folds = load_target(), load_folds()
    names = list(args.members)
    if args.all:
        names = [n for n in list_preds() if not n.startswith(("stack", "pool", "x_"))]  # own + ext_ only
    if args.no_ext:
        names = [n for n in names if not n.startswith("ext_")]
    P = {n: load_preds(n) for n in names}
    O = np.column_stack([np.clip(P[n][0], -30, 30) for n in names]).astype(np.float64)
    T = np.column_stack([np.clip(P[n][1], -30, 30) for n in names]).astype(np.float64)
    if args.rank:
        # logit of each member's empirical CDF over its own OOF values (label-free); test mapped through the same CDF
        for j in range(O.shape[1]):
            srt = np.sort(O[:, j])
            n = len(srt)
            f = lambda v: (np.searchsorted(srt, v, side="left") + np.searchsorted(srt, v, side="right")) / 2.0
            O[:, j], T[:, j] = [np.log((f(v) + 0.5) / (n - f(v) + 0.5)) for v in (O[:, j], T[:, j])]

    print("members:")
    for j, n in enumerate(names):
        print(f"  {n:28s} CV {auc(y, O[:, j]):.5f}")
    R = np.column_stack([rankdata(O[:, j]) for j in range(O.shape[1])])
    if len(names) > 1:
        print("rank-mean blend:", round(auc(y, R.mean(1)), 5))
        print("rank correlation matrix:\n", pd.DataFrame(np.corrcoef(R.T), index=names, columns=names).round(4).to_string())

    sel = list(range(len(names)))
    if args.select:
        sel, best = [], -1
        remaining = list(range(len(names)))
        while remaining:
            scores = []
            for j in remaining:
                o, _ = nested_lr(O[:, sel + [j]], T[:, sel + [j]], y, folds, args.C)
                scores.append((auc(y, o), j))
            s, j = max(scores)
            if s <= best + 1e-6:
                break
            best = s
            sel.append(j)
            remaining.remove(j)
            print(f"  + {names[j]:28s} nested CV {s:.5f}")
    oof, test = nested_lr(O[:, sel], T[:, sel], y, folds, args.C)
    chosen = [names[j] for j in sel]

    # weights of a meta-model fit on all rows (for reading only)
    mu, sd = O[:, sel].mean(0), O[:, sel].std(0) + 1e-9
    w = LogisticRegression(C=args.C, max_iter=2000).fit((O[:, sel] - mu) / sd, y).coef_[0]
    print("meta weights (standardized):", {n: round(float(v), 3) for n, v in zip(chosen, w)})
    man = save_preds(args.name, oof, test, y, folds, extra={"members": chosen, "C": args.C, "nested": True})
    if args.write:
        ids = pd.read_csv(os.path.join(DATA, "test.csv"), usecols=["id"])["id"]
        path = os.path.join(SUBS, f"{args.name}.csv")
        pd.DataFrame({"id": ids, "is_fraud": sigmoid(test)}).to_csv(path, index=False)
        print(f"submission written: {path}  (nested CV {man['cv_auc']:.5f})")


if __name__ == "__main__":
    main()
