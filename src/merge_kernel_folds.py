"""Merge per-fold outputs of a Kaggle kernel (possibly from several runs) into oof.npy / test.npy / fold_ids.npy.

The kernel writes fold{k}_idx.npy, fold{k}_oof.npy, fold{k}_test.npy (logits) and folds.npy. A run that hit
the time guard leaves some folds missing; rerun the kernel with FOLDS=<missing>, download both outputs, then:
  python -I src/merge_kernel_folds.py external/gpt2_tl external/gpt2_tl_run1 external/gpt2_tl_run2
  python -I src/import_external.py gpt2_tl external/gpt2_tl
The first argument is the output folder; the rest are downloaded run folders (later ones win on overlap).
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np

from common import N_FOLDS, auc, load_folds, load_target

out, runs = sys.argv[1], sys.argv[2:]
assert runs, __doc__
y, folds = load_target(), load_folds()
found = {}
for r in runs:
    fp = os.path.join(r, "folds.npy")
    if os.path.exists(fp):
        assert (np.load(fp, allow_pickle=False) == folds).all(), f"{r}: fold assignment differs from ours"
    for k in range(N_FOLDS):
        if os.path.exists(os.path.join(r, f"fold{k}_oof.npy")):
            found[k] = r
missing = sorted(set(range(N_FOLDS)) - set(found))
assert not missing, f"folds still missing: {missing} (rerun the kernel with FOLDS={','.join(map(str, missing))})"
oof, test = np.zeros(len(y)), 0.0
for k, r in sorted(found.items()):
    idx = np.load(os.path.join(r, f"fold{k}_idx.npy"), allow_pickle=False)
    assert (folds[idx] == k).all() and len(idx) == (folds == k).sum(), f"fold {k} indices from {r} do not match"
    oof[idx] = np.load(os.path.join(r, f"fold{k}_oof.npy"), allow_pickle=False)
    test = test + np.load(os.path.join(r, f"fold{k}_test.npy"), allow_pickle=False).astype(np.float64) / N_FOLDS
    print(f"fold {k} from {r}: AUC {auc(y[idx], oof[idx]):.5f}")
os.makedirs(out, exist_ok=True)
np.save(os.path.join(out, "oof.npy"), oof.astype(np.float32))
np.save(os.path.join(out, "test.npy"), np.asarray(test, dtype=np.float32))
np.save(os.path.join(out, "fold_ids.npy"), folds)
print(f"merged CV AUC {auc(y, oof):.5f} -> {out}")
