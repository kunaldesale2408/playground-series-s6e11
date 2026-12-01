"""Shared paths, data loading, fold handling and the prediction store.

Every model saves out-of-fold and test predictions as LOGITS in preds/:
    preds/oof_<name>.npy   float32, train.csv row order
    preds/test_<name>.npy  float32, test.csv row order
    preds/<name>.json      manifest: CV AUC, per-fold AUC, params, features, runtime
"""
import json
import os
import time

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")
ART = os.path.join(ROOT, "artifacts")
PREDS = os.path.join(ROOT, "preds")
SUBS = os.path.join(ROOT, "submissions")
for _d in (ART, PREDS, SUBS):
    os.makedirs(_d, exist_ok=True)

TARGET = "is_fraud"
N_FOLDS = 5
FOLD_SEED = 42  # community-standard split: StratifiedKFold(5, shuffle=True, random_state=42)

NUM_COLS = [
    "amount_usd", "hours_since_last_txn", "txn_count_last_24h", "distance_from_home_km",
    "card_age_months", "customer_age", "account_balance_usd", "cvv_retry_count",
    "velocity_score", "time_of_day_hour", "day_of_week", "merchant_risk_score", "prior_disputes",
]
CAT_COLS = ["merchant_category", "card_type", "auth_method", "channel", "device_type"]
BOOL_COLS = [
    "is_foreign_transaction", "is_new_merchant", "used_vpn", "ip_country_mismatch",
    "billing_shipping_mismatch", "is_ai_generated_scam_attempt",
]
FEATURES = NUM_COLS + CAT_COLS + BOOL_COLS
# columns written with decimals by the generator (digit / token keys apply to these)
FLOAT_COLS = [
    "amount_usd", "hours_since_last_txn", "distance_from_home_km",
    "account_balance_usd", "velocity_score", "merchant_risk_score",
]


def load_raw(as_text=False):
    """train, test, original. as_text=True keeps every column as the exact CSV string."""
    kw = {"dtype": str} if as_text else {}
    tr = pd.read_csv(os.path.join(DATA, "train.csv"), **kw)
    te = pd.read_csv(os.path.join(DATA, "test.csv"), **kw)
    og = pd.read_csv(os.path.join(DATA, "original", "credit_card_fraud_2026.csv"), **kw)
    return tr, te, og


def load_target():
    tr = pd.read_csv(os.path.join(DATA, "train.csv"), usecols=[TARGET])
    return tr[TARGET].astype(np.int8).values


def load_folds():
    return np.load(os.path.join(ART, "folds.npy"))


def fold_indices(folds, k):
    return np.where(folds != k)[0], np.where(folds == k)[0]


def to_logit(p, eps=1e-7):
    p = np.clip(np.asarray(p, dtype=np.float64), eps, 1 - eps)
    return np.log(p / (1 - p))


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.asarray(z, dtype=np.float64)))


def auc(y, s):
    return float(roc_auc_score(y, s))


def save_preds(name, oof_logit, test_logit, y, folds, extra=None):
    oof_logit = np.asarray(oof_logit, dtype=np.float32)
    test_logit = np.asarray(test_logit, dtype=np.float32)
    assert np.isfinite(oof_logit).all() and np.isfinite(test_logit).all(), "non-finite predictions"
    per_fold = [auc(y[folds == k], oof_logit[folds == k]) for k in range(N_FOLDS)]
    man = {
        "name": name,
        "cv_auc": auc(y, oof_logit),
        "fold_auc": per_fold,
        "saved": time.strftime("%Y-%m-%d %H:%M:%S"),
        "fold_seed": FOLD_SEED,
    }
    if extra:
        man.update(extra)
    np.save(os.path.join(PREDS, f"oof_{name}.npy"), oof_logit)
    np.save(os.path.join(PREDS, f"test_{name}.npy"), test_logit)
    with open(os.path.join(PREDS, f"{name}.json"), "w") as f:
        json.dump(man, f, indent=2, default=str)
    print(f"[saved] {name}: CV AUC {man['cv_auc']:.5f}  folds {[round(a, 5) for a in per_fold]}")
    return man


def load_preds(name):
    return (np.load(os.path.join(PREDS, f"oof_{name}.npy")),
            np.load(os.path.join(PREDS, f"test_{name}.npy")))


def list_preds():
    return sorted(f[4:-4] for f in os.listdir(PREDS) if f.startswith("oof_") and f.endswith(".npy"))


class Timer:
    def __init__(self, label):
        self.label = label

    def __enter__(self):
        self.t = time.time()
        return self

    def __exit__(self, *a):
        print(f"[time] {self.label}: {time.time() - self.t:.1f}s", flush=True)
