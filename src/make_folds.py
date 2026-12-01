"""Phase 0: save the shared fold assignment (community-standard split) to artifacts/folds.npy."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from sklearn.model_selection import StratifiedKFold

from common import ART, FOLD_SEED, N_FOLDS, load_target

y = load_target()
folds = np.full(len(y), -1, dtype=np.int8)
skf = StratifiedKFold(N_FOLDS, shuffle=True, random_state=FOLD_SEED)
for k, (_, va) in enumerate(skf.split(np.zeros(len(y)), y)):
    folds[va] = k
assert (folds >= 0).all()
np.save(os.path.join(ART, "folds.npy"), folds)
print("folds saved:", np.bincount(folds), "positives per fold:", [int(y[folds == k].sum()) for k in range(N_FOLDS)])
