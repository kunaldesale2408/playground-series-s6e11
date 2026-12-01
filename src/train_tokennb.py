"""Class-conditional token model ("naive Bayes done the generator's way").

The generator wrote the label first, then every column value as GPT-2 tokens. Given the label the columns are close to
independent (see discoveries.md), so the Bayes classifier is close to a sum over columns of
    log P(value | fraud) - log P(value | not fraud),
with each value's probability built token by token along its GPT-2 tokens (plus an END token):
    P_y(t | column, prefix) = (n_y(prefix, t) + a * B_y(t | column, position)) / (n_y(prefix) + a)
    B_y(t | column, position) = (n_y(position, t) + b * B(t | column, position)) / (n_y(position) + b)
    B(t | column, position)   = pooled over both labels, add-0.5 smoothed
All counts come from the training folds only (test: all train rows).

Outputs (preds/): tnb_sum (the plain sum of per-column log-ratios) and tnb_glm (logistic regression on the 24
per-column log-ratios, nested on the same folds).
Usage: python -I src/train_tokennb.py [--grid] [--a 10 --b 200]
"""
import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from build_features import gpt2_tokens
from common import FEATURES, N_FOLDS, auc, load_folds, load_raw, load_target, save_preds

END = "<END>"


def build_tables(tr, te):
    """Global value ids per (column, value string) and the trie edges of every unique value."""
    n_tr = len(tr)
    V = np.empty((n_tr + len(te), len(FEATURES)), np.int64)
    node_id, pos_id, tok_id = {}, {}, {}
    ev, en, ep, et = [], [], [], []
    off = 0
    for j, c in enumerate(FEATURES):
        s = pd.concat([tr[c], te[c]], ignore_index=True)
        codes, uniq = pd.factorize(s)
        V[:, j] = codes + off
        toks = gpt2_tokens(pd.Series(uniq))
        for u, val in enumerate(uniq):
            seq = toks[val] + [END]
            for i, t in enumerate(seq):
                nk = (j, tuple(seq[:i]))
                ev.append(off + u)
                en.append(node_id.setdefault(nk, len(node_id)))
                ep.append(pos_id.setdefault((j, i), len(pos_id)))
                et.append(tok_id.setdefault(t, len(tok_id)))
        off += len(uniq)
    E = {k: np.asarray(v, np.int64) for k, v in dict(ev=ev, en=en, ep=ep, et=et).items()}
    nt = len(tok_id)
    E["nt_key"] = np.unique(E["en"] * nt + E["et"], return_inverse=True)[1]
    E["pt_key"] = np.unique(E["ep"] * nt + E["et"], return_inverse=True)[1]
    # distinct tokens seen at each position (over all values): the add-0.5 floor's vocabulary size
    first = np.unique(E["pt_key"], return_index=True)[1]
    E["vpos"] = np.maximum(np.bincount(E["ep"][first], minlength=len(pos_id)), 1)
    return V, off, E


def value_llr(E, n_val, n1v, n0v, a, b):
    """Per unique value: sum over its tokens of log P1 - log P0."""
    w1, w0 = n1v[E["ev"]], n0v[E["ev"]]
    out = []
    pooled_pt = np.bincount(E["pt_key"], w1 + w0)
    pooled_p = np.bincount(E["ep"], w1 + w0)
    B = (pooled_pt[E["pt_key"]] + 0.5) / (pooled_p[E["ep"]] + 0.5 * E["vpos"][E["ep"]])
    for w in (w1, w0):
        n_pt, n_p = np.bincount(E["pt_key"], w), np.bincount(E["ep"], w)
        By = (n_pt[E["pt_key"]] + b * B) / (n_p[E["ep"]] + b)
        n_nt, n_n = np.bincount(E["nt_key"], w), np.bincount(E["en"], w)
        P = (n_nt[E["nt_key"]] + a * By) / (n_n[E["en"]] + a)
        out.append(np.log(P))
    return np.bincount(E["ev"], out[0] - out[1], minlength=n_val)


def llr_features(V, n_val, E, y, folds, a, b):
    """(n_all, 24) per-column log-ratios: OOF for train rows, all-train counts for test rows."""
    n_tr = len(y)
    L = np.zeros(V.shape, np.float64)
    for k in list(range(N_FOLDS)) + ["all"]:
        fit = np.ones(n_tr, bool) if k == "all" else folds != k
        Vf, yf = V[:n_tr][fit], y[fit]
        n1v = np.bincount(Vf[yf == 1].ravel(), minlength=n_val).astype(float)
        n0v = np.bincount(Vf[yf == 0].ravel(), minlength=n_val).astype(float)
        llr = value_llr(E, n_val, n1v, n0v, a, b)
        rows = np.arange(n_tr, len(V)) if k == "all" else np.where(folds == k)[0]
        L[rows] = llr[V[rows]]
    return L


def nested_glm(L, y, folds, C=1.0):
    n_tr = len(y)
    X, Xt = L[:n_tr], L[n_tr:]
    oof, test = np.zeros(n_tr), np.zeros(len(Xt))
    for k in range(N_FOLDS):
        f, v = folds != k, folds == k
        mu, sd = X[f].mean(0), X[f].std(0) + 1e-9
        m = LogisticRegression(C=C, solver="newton-cholesky", max_iter=200).fit((X[f] - mu) / sd, y[f])
        oof[v] = m.decision_function((X[v] - mu) / sd)
        test += m.decision_function((Xt - mu) / sd) / N_FOLDS
    return oof, test


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--grid", action="store_true")
    ap.add_argument("--a", type=float, default=10.0)
    ap.add_argument("--b", type=float, default=200.0)
    args = ap.parse_args()
    t0 = time.time()
    tr, te, _ = load_raw(as_text=True)
    y, folds = load_target(), load_folds()
    V, n_val, E = build_tables(tr, te)
    print(f"{n_val:,} unique values, {len(E['ev']):,} trie edges ({time.time() - t0:.0f}s)", flush=True)
    grid = [(a, b) for a in (2, 10, 50) for b in (20, 200, 2000)] if args.grid else [(args.a, args.b)]
    best = None
    for a, b in grid:
        L = llr_features(V, n_val, E, y, folds, a, b)
        s = auc(y, L[:len(y)].sum(1))
        print(f"a={a:<4g} b={b:<5g} naive-Bayes sum OOF AUC {s:.5f}  ({time.time() - t0:.0f}s)", flush=True)
        if best is None or s > best[0]:
            best = (s, a, b, L)
    s, a, b, L = best
    n_tr = len(y)
    per_col = sorted(((auc(y, L[:n_tr, j]), c) for j, c in enumerate(FEATURES)), reverse=True)
    print("per-column AUC of the log-ratio:", ", ".join(f"{c} {v:.3f}" for v, c in per_col[:10]))
    save_preds("tnb_sum", L[:n_tr].sum(1), L[n_tr:].sum(1), y, folds, extra={"a": a, "b": b})
    oof, test = nested_glm(L, y, folds)
    save_preds("tnb_glm", oof, test, y, folds, extra={"a": a, "b": b, "model": "LR on 24 per-column log-ratios"})
    np.save(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "artifacts", "tnb_llr.npy"),
            L.astype(np.float32))
    print(f"done in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
