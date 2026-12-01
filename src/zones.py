"""Zero-fraud zones: shift test rows in regions with no fraud in train down by a few logits.

Zone 1 (found by daoviet): merchant_risk_score < 13.1. 0 of 12,736 training rows are fraud; the threshold learned on
any four of our folds is 13.1 and the fifth fold has 0 frauds below it. pool_sel6's calibrated OOF expects 3.1 frauds
there (P(0) = 4.4% if it were right), and its band just above the edge is calibrated (7 frauds observed, 5.8 expected).
The original 20k dataset has 3 frauds below 13.1, so this is a property of the generator, not of the domain.
Zone 2 (goodpjw2008, decile box over column pairs; applied to rows outside zone 1): velocity_score <= 4.1 and
merchant_risk_score <= 20.0. The stack expects 0.7 frauds in its 6,051 extra rows, so its 0 is no evidence (P = 49%).

Why a shift and not the bottom (scratchpad zone_ev.py, pool_sel6 OOF, points):
  zone 1 shift   gain if fraud-free   expected loss if the stack's p were right
         2            +3.1                 -6.5
       100            +3.5                -16.3
With zone 1's evidence (likelihood ratio ~22 for fraud-free) a 2-logit shift is positive under any prior on the zone
being fraud-free, while the full push loses if that prior is below ~10%. Zone 2 is only worth ~1 logit.
Usage: python -I src/zones.py STACK [--shift 1=2 2=1] [--suffix z]  -> CV deltas, submissions/STACK_<suffix>.csv
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import pandas as pd

from common import DATA, SUBS, auc, load_folds, load_preds, load_target, sigmoid

ZONES = {
    1: lambda d: d["merchant_risk_score"].values < 13.1,
    2: lambda d: (d["velocity_score"].values <= 4.1) & (d["merchant_risk_score"].values <= 20.0),
}
DEFAULT_SHIFT = {1: 2.0, 2: 1.0}  # logits


def zone_mask(df, zones):
    m = np.zeros(len(df), bool)
    for z in zones:
        m |= ZONES[z](df)
    return m


def apply_zones(score, df, shift):
    """Each row is shifted once, by the largest shift among the zones it falls in."""
    s = np.asarray(score, np.float64).copy()
    d = np.zeros(len(df))
    for z, v in shift.items():
        d = np.where(ZONES[z](df), np.maximum(d, v), d)
    return s - d, d > 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stack")
    ap.add_argument("--shift", nargs="+", default=None, help="zone=logits, e.g. 1=2 2=1 (100 = to the bottom)")
    ap.add_argument("--suffix", default="z")
    a = ap.parse_args()
    shift = ({int(k): float(v) for k, v in (x.split("=") for x in a.shift)} if a.shift else DEFAULT_SHIFT)
    y, folds = load_target(), load_folds()
    cols = ["merchant_risk_score", "velocity_score"]
    tr = pd.read_csv(os.path.join(DATA, "train.csv"), usecols=cols)
    te = pd.read_csv(os.path.join(DATA, "test.csv"), usecols=["id"] + cols)
    oof, test = load_preds(a.stack)[:2]
    o2, mtr = apply_zones(oof, tr, shift)
    t2, mte = apply_zones(test, te, shift)
    assert y[mtr].sum() == 0, f"zones hold {y[mtr].sum()} training frauds"
    fa = lambda s: np.array([auc(y[folds == k], s[folds == k]) for k in range(5)])
    d = (fa(o2) - fa(oof)) * 1e5
    print(f"{a.stack} shifts {shift}: train rows {mtr.sum():,} (0 frauds), test rows {mte.sum():,}")
    print(f"OOF {auc(y, oof):.6f} -> {auc(y, o2):.6f} ({(auc(y, o2) - auc(y, oof)) * 1e5:+.2f} pts)  folds "
          + " ".join(f"{v:+.2f}" for v in d) + f"  up {(d > 0).sum()}/5")
    path = os.path.join(SUBS, f"{a.stack}_{a.suffix}.csv")
    pd.DataFrame({"id": te["id"].values, "is_fraud": sigmoid(t2)}).to_csv(path, index=False)
    print(f"written {path}")


if __name__ == "__main__":
    main()
