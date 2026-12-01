"""Register public same-fold OOF/test pairs into preds/ as ext_<name>, after checking the fold assignment.

Usage: python -I src/import_external.py <name> <dir> [--prob]
  <dir> must contain oof.npy and test.npy (and optionally fold_ids.npy, which is checked against ours).
  --prob: arrays are probabilities (converted to logits); default assumes logits.
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np

from common import load_folds, load_target, save_preds, to_logit

ap = argparse.ArgumentParser()
ap.add_argument("name")
ap.add_argument("dir")
ap.add_argument("--prob", action="store_true")
a = ap.parse_args()

y, folds = load_target(), load_folds()
fp = os.path.join(a.dir, "fold_ids.npy")
if os.path.exists(fp):
    f2 = np.load(fp, allow_pickle=False)
    assert (f2 == folds).all(), "fold assignment differs from ours: cannot stack"
    print("fold ids verified")
else:
    print("WARNING: no fold_ids.npy, fold match not verified")
oof = np.load(os.path.join(a.dir, "oof.npy"), allow_pickle=False).astype(np.float64)
test = np.load(os.path.join(a.dir, "test.npy"), allow_pickle=False).astype(np.float64)
assert oof.shape == y.shape and test.ndim == 1
if a.prob:
    oof, test = to_logit(oof), to_logit(test)
save_preds("ext_" + a.name, np.clip(oof, -30, 30), np.clip(test, -30, 30), y, folds, extra={"source": a.dir})
