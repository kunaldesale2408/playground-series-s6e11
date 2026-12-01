"""Refit a saved stack's members (minus --drop, plus --add) with the same nested L2-LR on rank-logits as stack_pool.

Writes preds/<name> (nested OOF, test = mean of the 5 meta-models) and submissions/<name>.csv.
Usage: python -I src/refit_stack.py --base pool_sel7a --name pool_sel7b --drop x_a x_b [--add x_c] [--C 1.0]
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import pandas as pd

from common import PREDS, ROOT, auc, load_folds, load_preds, load_target, save_preds, sigmoid
from stack_pool import fit_lr, nested, rank_logit

ap = argparse.ArgumentParser()
ap.add_argument("--base", required=True)
ap.add_argument("--name", required=True)
ap.add_argument("--drop", nargs="*", default=[])
ap.add_argument("--add", nargs="*", default=[])
ap.add_argument("--C", type=float, default=None)
a = ap.parse_args()
t0 = time.time()
y, folds = load_target(), load_folds()
man = json.load(open(os.path.join(PREDS, f"{a.base}.json")))
assert all(d in man["members"] for d in a.drop), [d for d in a.drop if d not in man["members"]]
names = [n for n in man["members"] if n not in a.drop] + [n for n in a.add if n not in man["members"]]
C = man["C"] if a.C is None else a.C
O = np.empty((len(y), len(names)), np.float32)
T = None
for j, n in enumerate(names):
    o, t = load_preds(n)
    if T is None:
        T = np.empty((len(t), len(names)), np.float32)
    O[:, j], T[:, j] = rank_logit(o), rank_logit(t)
oof, test = nested(O, T, y, folds, C)
fa = [auc(y[folds == k], oof[folds == k]) for k in range(5)]
mu, sd = O.mean(0, dtype=np.float64), O.std(0, dtype=np.float64) + 1e-9
w = pd.Series(fit_lr((O - mu) / sd, y, C).coef_[0], index=names).sort_values(key=np.abs, ascending=False)
save_preds(a.name, oof, test, y, folds, extra={"members": names, "C": C, "rank_logit": True,
                                               "weights": w.round(4).to_dict(), "refit_of": a.base,
                                               "dropped": a.drop, "added": a.add})
ids = pd.read_csv(os.path.join(ROOT, "data", "test.csv"), usecols=["id"])["id"]
path = os.path.join(ROOT, "submissions", f"{a.name}.csv")
pd.DataFrame({"id": ids, "is_fraud": sigmoid(test)}).to_csv(path, index=False)
print(f"{a.name}: {len(names)} members, C={C}, nested CV {auc(y, oof):.6f} folds {[round(x, 5) for x in fa]}; "
      f"wrote {path} ({time.time() - t0:.0f}s)")
