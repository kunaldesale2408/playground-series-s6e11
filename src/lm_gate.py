"""Go / no-go check for a new LM member from ONE finished fold (before paying for the other four).

On the held-out rows of fold k only:
  1. the new LM's AUC next to the public LMs' AUC on the same rows;
  2. its rank correlation with the public LMs and with the current stack (diversity);
  3. does it add to the stack? Inner 5-fold CV inside fold k's rows (stratified, fixed seed): logistic regression
     on [current stack's members] vs [members + new LM], same C. Reported per inner fold and pooled.
Usage: python -I src/lm_gate.py <run dir with fold{k}_oof.npy and fold{k}_idx.npy> [--fold 0] [--stack pool_sel2_no_unverified]
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from scipy.stats import rankdata
from sklearn.model_selection import StratifiedKFold

from common import PREDS, auc, load_folds, load_preds, load_target
from stack_pool import fit_lr, rank_logit

ap = argparse.ArgumentParser()
ap.add_argument("run")
ap.add_argument("--fold", type=int, default=0)
ap.add_argument("--stack", default="pool_sel2_no_unverified")
a = ap.parse_args()
y, folds = load_target(), load_folds()
k = a.fold
idx = np.load(os.path.join(a.run, f"fold{k}_idx.npy"), allow_pickle=False)
lm = np.load(os.path.join(a.run, f"fold{k}_oof.npy"), allow_pickle=False).astype(np.float64)
assert (folds[idx] == k).all() and len(idx) == (folds == k).sum(), "fold rows do not match our split"
yk = y[idx]
print(f"fold {k}: {len(idx):,} rows, {int(yk.sum()):,} frauds")
print(f"new LM AUC {auc(yk, lm):.5f}")
pub = ["ext_gpt2_masaya", "x_lm__megayak_lm", "x_lm__gpt2_s2026", "x_lm__lm7"]
for n in pub:
    o = load_preds(n)[0][idx]
    print(f"  {n:20s} AUC {auc(yk, o):.5f}   rank corr with new LM {np.corrcoef(rankdata(o), rankdata(lm))[0, 1]:.4f}")
stack = load_preds(a.stack)[0][idx]
print(f"  {a.stack:20s} AUC {auc(yk, stack):.5f}   rank corr with new LM {np.corrcoef(rankdata(stack), rankdata(lm))[0, 1]:.4f}")

man = json.load(open(os.path.join(PREDS, f"{a.stack}.json")))
O = np.column_stack([rank_logit(load_preds(n)[0][idx]) for n in man["members"]]).astype(np.float64)
X1 = np.column_stack([O, rank_logit(lm)])
C = man["C"]
inner = np.zeros(len(idx), int)
for j, (_, v) in enumerate(StratifiedKFold(5, shuffle=True, random_state=0).split(O, yk)):
    inner[v] = j


def cv(X):
    out = np.zeros(len(idx))
    for j in range(5):
        f, v = inner != j, inner == j
        mu, sd = X[f].mean(0), X[f].std(0) + 1e-9
        out[v] = fit_lr((X[f] - mu) / sd, yk[f], C).decision_function((X[v] - mu) / sd)
    return out


o0, o1 = cv(O), cv(X1)
f0 = [auc(yk[inner == j], o0[inner == j]) for j in range(5)]
f1 = [auc(yk[inner == j], o1[inner == j]) for j in range(5)]
d = (auc(yk, o1) - auc(yk, o0)) * 1e5
print(f"\nstack inside fold {k} (inner 5-fold): without {auc(yk, o0):.5f}  with new LM {auc(yk, o1):.5f}  "
      f"delta {d:+.1f} pts, inner folds up {sum(b > c for c, b in zip(f0, f1))}/5")
print("per inner fold (pts):", " ".join(f"{(b - c) * 1e5:+.1f}" for c, b in zip(f0, f1)))
# reference: the same test for a public LM that is known to help (left out of the base, then added back)
for ref in ("x_lm__megayak_lm",):
    if ref in man["members"]:
        j = man["members"].index(ref)
        Ob = np.delete(O, j, axis=1)
        r0, r1 = cv(Ob), cv(np.column_stack([Ob, O[:, j]]))
        print(f"reference: {ref} added back to the stack without it: delta {(auc(yk, r1) - auc(yk, r0)) * 1e5:+.1f} pts")
# Lower-noise test with nothing fitted: move the stack's rank-logit a little towards one model (rank-logit) and
# compare fold-k AUC. Public LMs are references: they are already inside the stack, so their nudges show the noise
# floor; a model with signal the stack lacks should beat them.
print("\nnudge test on fold rows (no fitting): AUC change in pts for stack + w * model")
sr = rank_logit(stack)
base_auc = auc(yk, sr)
cands = {"NEW LM": lm, **{n: load_preds(n)[0][idx] for n in pub}}
nud = {}
for n, v in cands.items():
    zr = rank_logit(v)
    nud[n] = [(auc(yk, (1 - w) * sr + w * zr) - base_auc) * 1e5 for w in (0.01, 0.02, 0.05)]
    print(f"  {n:20s} w=0.01 {nud[n][0]:+6.1f}  w=0.02 {nud[n][1]:+6.1f}  w=0.05 {nud[n][2]:+6.1f}")
ref_best = max(max(nud[n][:2]) for n in pub)
ok_auc = auc(yk, lm) >= 0.946
ok_nudge = max(nud["NEW LM"][:2]) > max(0.0, ref_best)
print(f"\nchecks: AUC >= 0.946: {ok_auc};  nudge beats every public LM's nudge and 0: {ok_nudge};  "
      f"inner-CV delta > 0: {d > 0}")
print("GO" if ok_auc and (ok_nudge or d > 0) else "NO-GO: stop before paying for the other folds")
