"""Nested out-of-fold target encoding of every key, cached per outer fold.

For outer fold k:
  * training-fold rows get encodings from an inner 5-fold split of the training fold (never their own label)
  * validation-fold rows and test rows get encodings fitted on the whole training fold
Output: artifacts/te/te_f{k}_s{seed}.npy, float32 (n_all, n_keys), smoothed fraud-rate LOGITS.
Usage: python -I src/build_te.py [--seed 0] [--m 20]
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from sklearn.model_selection import StratifiedKFold

from common import ART, N_FOLDS, Timer, fold_indices, load_folds, load_target


def dedupe(codes, names):
    """Drop keys whose code arrays are identical to an earlier key (same partition of rows)."""
    seen, keep = {}, []
    for j, n in enumerate(names):
        h = hash(codes[:, j].tobytes())
        if h in seen and np.array_equal(codes[:, seen[h]], codes[:, j]):
            continue
        seen[h] = j
        keep.append(j)
    return keep


def encode(code_col, y, fit_idx, apply_idx, m, prior, K):
    s = np.bincount(code_col[fit_idx], weights=y[fit_idx], minlength=K)
    c = np.bincount(code_col[fit_idx], minlength=K)
    rate = (s + m * prior) / (c + m)
    return np.log(rate / (1 - rate))[code_col[apply_idx]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--m", type=float, default=20.0)
    args = ap.parse_args()

    y = load_target().astype(np.float64)
    folds = load_folds()
    n_tr = len(y)
    codes = np.load(os.path.join(ART, "keys.npy"))
    names = json.load(open(os.path.join(ART, "keys.json")))
    keep = dedupe(codes, names)
    codes = np.ascontiguousarray(codes[:, keep].T)  # (n_keys, n_all) for fast per-key access
    names = [names[j] for j in keep]
    Ks = codes.max(axis=1) + 1
    n_all = codes.shape[1]
    test_idx = np.arange(n_tr, n_all)
    os.makedirs(os.path.join(ART, "te"), exist_ok=True)
    json.dump(names, open(os.path.join(ART, "te", "te_cols.json"), "w"), indent=1)
    print(f"{len(names)} keys after dedupe (from {len(keep)} kept)")

    for k in range(N_FOLDS):
        path = os.path.join(ART, "te", f"te_f{k}_s{args.seed}.npy")
        out = np.lib.format.open_memmap(path, mode="w+", dtype=np.float32, shape=(n_all, len(names)))
        tr_idx, va_idx = fold_indices(folds, k)
        inner = list(StratifiedKFold(5, shuffle=True, random_state=1000 + args.seed).split(tr_idx, y[tr_idx]))
        prior = y[tr_idx].mean()
        with Timer(f"fold {k}"):
            for j in range(len(names)):
                col = np.empty(n_all, dtype=np.float32)
                cc = codes[j]
                for a, b in inner:
                    col[tr_idx[b]] = encode(cc, y, tr_idx[a], tr_idx[b], args.m, y[tr_idx[a]].mean(), Ks[j])
                ab = np.concatenate([va_idx, test_idx])
                col[ab] = encode(cc, y, tr_idx, ab, args.m, prior, Ks[j])
                out[:, j] = col
        out.flush()
        del out


if __name__ == "__main__":
    main()
