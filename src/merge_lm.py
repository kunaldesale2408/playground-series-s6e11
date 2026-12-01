"""Merge our own target-first LM folds (Colab and Kaggle runs) into one stack member.

Each run dir holds fold{k}_oof.npy, fold{k}_idx.npy and fold{k}_test.npy (logits) for the folds it ran.
Every fold 0-4 must come from exactly one dir; test = mean of the five fold models' test logits.
Usage: python -I src/merge_lm.py external/lm_colab_f0 external/lm_colab_f1 ... [--name own_lm_tf]
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np

from common import auc, load_folds, load_target, save_preds

ap = argparse.ArgumentParser()
ap.add_argument("dirs", nargs="+")
ap.add_argument("--name", default="own_lm_tf")
a = ap.parse_args()
y, folds = load_target(), load_folds()
src = {}
for d in a.dirs:
    for k in range(5):
        if os.path.exists(os.path.join(d, f"fold{k}_oof.npy")):
            assert k not in src, f"fold {k} found in both {src[k]} and {d}"
            src[k] = d
missing = sorted(set(range(5)) - set(src))
assert not missing, f"missing folds {missing}"
oof, test = np.full(len(y), np.nan), []
for k in range(5):
    d = src[k]
    idx = np.load(os.path.join(d, f"fold{k}_idx.npy"), allow_pickle=False)
    assert (folds[idx] == k).all() and len(idx) == (folds == k).sum(), f"fold {k} rows in {d} do not match our split"
    oof[idx] = np.load(os.path.join(d, f"fold{k}_oof.npy"), allow_pickle=False)
    t = np.load(os.path.join(d, f"fold{k}_test.npy"), allow_pickle=False).astype(np.float64)
    test.append(t)
    print(f"fold {k} from {d}: AUC {auc(y[idx], oof[idx]):.5f}, test mean {t.mean():+.3f} sd {t.std():.3f}")
assert np.isfinite(oof).all()
T = np.column_stack(test)
print("test rank corr between fold models (min):", round(float(np.corrcoef(T.argsort(0).argsort(0).T).min()), 4))
save_preds(a.name, oof, T.mean(1), y, folds,
           {"source": {str(k): src[k] for k in range(5)}, "prediction_scale": "logit",
            "model": "own GPT-2 target-first LM, 4 epochs, K_OOF 6, K_TEST 3"})
