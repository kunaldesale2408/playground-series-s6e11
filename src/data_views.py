"""Assemble per-fold model matrices from base.parquet + the cached nested TE of that fold."""
import json
import os

import numpy as np
import pandas as pd

from common import ART, BOOL_COLS, CAT_COLS, FEATURES, NUM_COLS

RAW = NUM_COLS + BOOL_COLS + CAT_COLS + ["n_flags"]


def _meta():
    return json.load(open(os.path.join(ART, "meta.json")))


def te_names():
    return json.load(open(os.path.join(ART, "te", "te_cols.json")))


def base_columns(view):
    cols = _meta()["base_cols"]
    if view == "raw":
        return RAW
    if view == "te":
        cnt = [c for c in cols if c.startswith("cnt__") and (c[5:] in FEATURES or c.endswith(("__dec", "__x10")))]
        og = ["og__" + c for c in FEATURES] + ["og_lr_logit"]
        extra = [c for c in cols if c.startswith(("inog__", "snapd__"))]
        return RAW + cnt + og + extra
    if view == "teonly":
        return ["og_lr_logit"]
    if view == "glm":
        return BOOL_COLS + ["og_lr_logit"] + ["og__" + c for c in FEATURES]
    raise ValueError(view)


def load_view(view, k, seed=0, te_subset=None):
    """Returns (X_all DataFrame for train+test rows of fold k's encodings, n_train)."""
    meta = _meta()
    base = pd.read_parquet(os.path.join(ART, "base.parquet"), columns=base_columns(view))
    if view == "raw":
        return base, meta["n_train"]
    names = te_names()
    te = np.load(os.path.join(ART, "te", f"te_f{k}_s{seed}.npy"), mmap_mode="r")
    idx = list(range(len(names))) if te_subset is None else [names.index(n) for n in te_subset]
    te_df = pd.DataFrame(np.asarray(te[:, idx]), columns=["te__" + names[i] for i in idx])
    return pd.concat([base, te_df], axis=1), meta["n_train"]
