"""Import public same-fold OOF/test banks from external/pub/ into preds/ as x_<src>__<member>.

Every source has its own format (probabilities, logits, within-fold ranks, CSV, npz, fold-mean or full-refit
test). All are stored as monotone logit-like scores; the stacker should use --rank so only orderings matter.
Fold IDs are asserted equal to ours wherever the source ships them; sources without fold IDs are marked
fold_check="claimed" in the manifest. Stack outputs (masaya v10, malyshev anchor, wguesdon stack reference)
are deliberately NOT imported: feeding a stack back into a stack leaks.

All files are untrusted downloads: arrays are read with allow_pickle=False, no shipped code is executed.
Usage: python -I src/import_pool.py [--only good_bank alex ...]
"""
import argparse
import glob
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import pandas as pd

from common import ROOT, load_folds, load_target, save_preds

PUB = os.path.join(ROOT, "external", "pub")
N_TR, N_TE = 699_960, 299_984


def as_score(a):
    """Probabilities (or ranks) in [0,1] -> logit; anything else is taken as already logit-scaled."""
    a = np.asarray(a, dtype=np.float64).ravel()
    assert np.isfinite(a).all(), "non-finite values"
    if a.min() >= 0.0 and a.max() <= 1.0:
        p = np.clip(a, 1e-7, 1 - 1e-7)
        return np.log(p / (1 - p))
    return np.clip(a, -30, 30)


def check_folds(f, folds, src):
    f = np.asarray(f).astype(np.int64).ravel()
    assert f.shape == folds.shape and (f == folds).all(), f"{src}: fold assignment differs from ours"


class Importer:
    def __init__(self):
        self.y, self.folds = load_target(), load_folds()
        self.n = 0

    def add(self, src, name, oof, test, fold_check, extra=None):
        oof, test = as_score(oof), as_score(test)
        assert oof.shape == (N_TR,) and test.shape == (N_TE,), f"{src}/{name}: bad shapes {oof.shape} {test.shape}"
        nm = f"x_{src}__{name}"
        save_preds(nm, oof, test, self.y, self.folds,
                   extra={"source": src, "member": name, "fold_check": fold_check, **(extra or {})})
        self.n += 1


def good_bank(I):
    d = os.path.join(PUB, "goodpjw2008__s6e11-oof-bank")
    f = pd.read_csv(os.path.join(d, "folds.csv"))
    assert (f["id"].values == np.arange(N_TR)).all()
    check_folds(f["fold"].values, I.folds, "good_bank")
    man = pd.read_csv(os.path.join(d, "manifest.csv"))
    for _, r in man.iterrows():
        I.add("gb", r["name"], np.load(os.path.join(d, f"oof_{r['name']}.npy"), allow_pickle=False),
              np.load(os.path.join(d, f"test_{r['name']}.npy"), allow_pickle=False), "verified",
              {"test_kind": r["test_kind"], "family": r["family"], "core": bool(r["core"])})


def good_art(I):
    """Only members absent from the OOF bank (the rest are the same arrays)."""
    d = os.path.join(PUB, "goodpjw2008__s6e11-fraud-series-artifacts")
    bank = set(pd.read_csv(os.path.join(PUB, "goodpjw2008__s6e11-oof-bank", "manifest.csv"))["name"])
    for fo in sorted(glob.glob(os.path.join(d, "*_oof.npy"))):
        name = os.path.basename(fo)[:-8]
        if name in bank:
            continue
        ft = next((os.path.join(d, f"{name}_{s}.npy") for s in ("test", "full")
                   if os.path.exists(os.path.join(d, f"{name}_{s}.npy"))), None)
        if ft is None:
            continue
        I.add("ga", name, np.load(fo, allow_pickle=False), np.load(ft, allow_pickle=False), "same author as bank")
    # gb_s*_glmoof (the GLM init logits) have no matching test file, so they are skipped.


def alex(I):
    d = os.path.join(PUB, "alexchilton__s6e11-oof-predictions")
    man = json.load(open(os.path.join(d, "oof_manifest.json")))
    for h in sorted(man):
        fo, ft = os.path.join(d, f"oof_{h}.npy"), os.path.join(d, f"test_{h}.npy")
        if not (os.path.exists(fo) and os.path.exists(ft)):
            continue
        nm = man[h]["name"].lower().replace(" ", "_").replace("+", "p").replace("/", "_")
        I.add("ac", f"{nm}_{h[:6]}", np.load(fo, allow_pickle=False), np.load(ft, allow_pickle=False), "claimed",
              {"desc": man[h]["name"], "their_auc": man[h].get("oof_auc")})


def sadam(I):
    d = os.path.join(PUB, "sadamtorres__ps-s6e11-tabpfn-gbdt-oof-test-pairs")
    for fo in sorted(glob.glob(os.path.join(d, "pair_oof_*.csv"))):
        m = os.path.basename(fo)[9:-4]
        o, t = pd.read_csv(fo), pd.read_csv(os.path.join(d, f"pair_test_{m}.csv"))
        assert (o["id"].values == np.arange(N_TR)).all() and (t["id"].values == np.arange(N_TR, N_TR + N_TE)).all()
        I.add("st", m, o["is_fraud"].values, t["is_fraud"].values,
              "claimed (10 folds)" if m.startswith("v6") else "claimed")


def masaya_tabpack(I):
    z = np.load(os.path.join(PUB, "masayakawamata__s6e11-tabpack-cpu-starter-predictions", "predictions.npz"),
                allow_pickle=False)
    assert (z["train_id"] == np.arange(N_TR)).all() and (z["test_id"] == np.arange(N_TR, N_TR + N_TE)).all()
    check_folds(z["fold"], I.folds, "tabpack")
    I.add("mk", "tabpack", z["oof"], z["test"], "verified")


def malyshev(I):
    d = os.path.join(PUB, "malyshevdanil__s6e11-pooled-stack-v9")
    z = np.load(os.path.join(d, "pool_bank.npz"), allow_pickle=False)
    assert (z["y"].astype(np.int64) == I.y).all(), "malyshev bank labels are in a different row order"
    names = json.load(open(os.path.join(d, "pool_manifest.json")))["names"]
    for j, n in enumerate(names):
        if n.startswith("good_"):  # copies of goodpjw2008 members already imported from the bank
            continue
        I.add("md", n, z["oof"][:, j], z["test"][:, j], "claimed")


def wguesdon(I):
    d = os.path.join(PUB, "wguesdon__s6e11-tree-ensemble-predictions")
    f = pd.read_csv(os.path.join(d, "folds.csv"))
    fcol = [c for c in f.columns if "fold" in c.lower()][0]
    check_folds(f[fcol].values, I.folds, "wguesdon")
    for m in json.load(open(os.path.join(d, "manifest.json")))["base_models"]:
        z = np.load(os.path.join(d, f"{m}.npz"), allow_pickle=False)
        assert (z["train_id"] == np.arange(N_TR)).all() and (z["test_id"] == np.arange(N_TR, N_TR + N_TE)).all()
        test = np.mean([as_score(r) for r in z["fold_test"]], axis=0)
        oof = z["oof"] if "oof" in z.files else np.mean([as_score(c) for c in z["seed_oof"].T], axis=0)  # seed bag
        I.add("wg", m, oof, test, "verified")


def queyrusi(I):
    z = np.load(os.path.join(PUB, "queyrusi__fraud-shared-digit-cnn-weights", "predictions.npz"), allow_pickle=False)
    assert (z["ids_train"] == np.arange(N_TR)).all() and (z["ids_test"] == np.arange(N_TR, N_TR + N_TE)).all()
    check_folds(z["folds"], I.folds, "queyrusi")
    I.add("qy", "digit_cnn_bag3", z["oof"], z["test"], "verified", {"note": "OOF ranked within fold"})


# ---- sources published 2026-11-07 .. 11-15, downloaded to external/pub2 (one folder per dataset / kernel output) ----
PUB2 = os.path.join(ROOT, "external", "pub2")


def _ld(*p):
    return np.load(os.path.join(PUB2, *p), allow_pickle=False)


def lms(I):
    """Target-first language models: megayak (own compact format), goodpjw2008 GPT-2 seed 2026, compact LM seed 7."""
    d = "megayak__s6e11-target-first-lm"
    o = _ld(d, "lm_oof.npy")
    assert not np.isnan(o).any(), "megayak LM still has unfinished folds"
    I.add("lm", "megayak_lm", o, _ld(d, "lm_test.npy"), "claimed (README)")
    d = "goodpjw2008__s6e11-target-first-gpt2-seed-2026"
    I.add("lm", "gpt2_s2026", _ld(d, "gpt2_s2026_oof_5fold.npy"), _ld(d, "gpt2_s2026_test_5fold.npy"), "claimed (README)")
    d = "goodpjw2008__s6e11-compact-lm-seed7"
    I.add("lm", "lm7", _ld(d, "lm7_oof_5fold.npy"), _ld(d, "lm7_test_5fold.npy"), "claimed (README)")


# streams of amanatar's q17 bundle that are imported from their primary source instead; megayak_shallow_tree is
# megayak's final blend (a stack output; its test side also drifts from its OOF side: corr with gb_bag5 0.998 -> 0.9925)
Q17_SKIP = {"megayak_5f_lm", "masaya_gpt2", "lm7_5fold", "gpt2_seed2026", "gbn_bag5_w512", "gb_bag5",
            "sadam_v6_gb_xgb", "sadam_v6_gb_lgb", "megayak_shallow_tree"}


def q17(I):
    """amanatar's rank-1 q17 bundle: 16 public streams on one file. The 0.95370 anchor is a stack output: not imported."""
    z = _ld("amanatar__s6e11-rank1-q17-meta-bundle", "rank1_q17_streams.npz")
    check_folds(z["folds"], I.folds, "q17")
    assert (z["y_train"].astype(np.int64) == I.y).all()
    for s in z["stream_names"]:
        s = str(s)
        if s not in Q17_SKIP:
            I.add("q17", s, z[f"oof_{s}"], z[f"test_{s}"], "verified")


def sovereign(I):
    """amanatar's vault: only the single BPE-pair model; the other arrays are stack outputs (would leak)."""
    d = "amanatar__s6e11-sovereign-oof-test-and-orthogonal-vault"
    check_folds(_ld(d, "folds_skf5_seed42.npy"), I.folds, "sovereign")
    I.add("sv", "s24_bpe", _ld(d, "oof_s24_chimera_bpe_synergy.npy"), _ld(d, "test_s24_chimera_bpe_synergy.npy"),
          "verified")


# alexchilton's "frozen public banks" are byte copies of megayak's GLM boosts (imported below from megayak's kernel)
# and of alexchilton's GLM (in the q17 bundle), so that dataset is not imported.


def megayak(I):
    """Kernel output of megayak's shallow-tree stack: OOF + fold-mean test for 8 members."""
    d = "k__megayak__s6e11-per-value-digit-te-shallow-tree-stack"
    for m in ("glm_boost", "glm_boost_c", "glm_boost_raw", "glm_boost_xgb", "glm_cnt", "lgb_raw", "lgb_te20", "xgb_te20"):
        I.add("mg", m, _ld(d, f"oof_{m}.npy"), _ld(d, f"foldavg_{m}.npy"), "claimed")


def lazyyeou(I):
    """Kernel output: seed bags only (single seeds are near-copies of the bags); test = full refit."""
    d = "k__lazyyeou__s6e11-digit-trie-te-joint-glm-nested-stack"
    f = pd.read_csv(os.path.join(PUB2, d, "folds.csv"))
    assert (f["id"].values == np.arange(N_TR)).all()
    check_folds(f["fold"].values, I.folds, "lazyyeou")
    for m in ("glm_joint_96key", "lgb_l4_bag", "lgb_rawview", "lgb_s100_bag", "xgb_d2_bag", "xgb_l4_bag"):
        I.add("lz", m, _ld(d, "preds", f"{m}_oof.npy"), _ld(d, "preds", f"{m}_full.npy"), "verified",
              {"test_kind": "refit"})


def yekenot(I):
    """RealMLP (pytabkit), kernel version of 2026-11-15 (the q17 bundle holds an older run)."""
    d = os.path.join(PUB2, "k__yekenot__ps-s6-e11-realmlp-pytabkit")
    o, t = pd.read_csv(os.path.join(d, "oof_preds.csv")), pd.read_csv(os.path.join(d, "submission.csv"))
    assert (o["id"].values == np.arange(N_TR)).all() and (t["id"].values == np.arange(N_TR, N_TR + N_TE)).all()
    I.add("yk", "realmlp_1115", o["is_fraud"].values, t["is_fraud"].values, "claimed")


def golem(I):
    d = "dariushafshar__s6e11-golem-oof-library"
    check_folds(_ld(d, "folds_seed42.npy"), I.folds, "golem")
    man = pd.read_csv(os.path.join(PUB2, d, "manifest.csv")).set_index("member")
    for m in man.index:
        I.add("dh", m, _ld(d, f"oof_{m}.npy"), _ld(d, f"test_{m}.npy"), "verified",
              {"desc": str(man.loc[m, "implementation"])})


def mathson(I):
    d = "mathsonchain__s6e11-fraud-oof-test-17-single-models"
    check_folds(_ld(d, "fold_ids.npy"), I.folds, "mathson")
    for fo in sorted(glob.glob(os.path.join(PUB2, d, "oof_*.npy"))):
        m = os.path.basename(fo)[4:-4]
        I.add("mc", m, _ld(d, f"oof_{m}.npy"), _ld(d, f"test_{m}.npy"), "verified")


def _csv_pair(I, d):
    o = pd.read_csv(os.path.join(PUB2, d, "oof.csv"))
    t = pd.read_csv(os.path.join(PUB2, d, "test_preds.csv"))
    assert (o["id"].values == np.arange(N_TR)).all() and (t["id"].values == np.arange(N_TR, N_TR + N_TE)).all()
    assert (o["is_fraud"].values.astype(np.int64) == I.y).all(), f"{d}: labels in a different row order"
    return o, t


def sameer(I):
    """sameershaikh27's kernel outputs; test = fold mean unless noted. 'blend' columns are stacks: not imported."""
    k = "k__sameershaikh27__"
    I.add("ss", "gb10_bag", _ld(k + "s6e11-fraud-glm-boost-on-ten-folds", "gb10_bag_oof.npy"),
          _ld(k + "s6e11-fraud-glm-boost-on-ten-folds", "gb10_bag_test.npy"), "claimed (10 folds)")
    I.add("ss", "gb_bag", _ld(k + "s6e11-fraud-glm-boost-seed-bag-and-full-refit", "gb_bag_oof.npy"),
          _ld(k + "s6e11-fraud-glm-boost-seed-bag-and-full-refit", "gb_bag_test.npy"), "claimed")
    I.add("ss", "dcnn_bag", _ld(k + "s6e11-fraud-digit-sequence-cnn-member", "dcnn_bag_oof.npy"),
          _ld(k + "s6e11-fraud-digit-sequence-cnn-member", "dcnn_bag_test.npy"), "claimed")
    # digit-key trees + RealMLP + GLM (this kernel repeats the trees of the 4-leaf-trees kernel byte for byte)
    o, t = _csv_pair(I, k + "s6e11-fraud-realmlp-glm-stack-on-digit-te")
    for m in ("lgb_dig_s20", "lgb_dig_s100", "xgb_dig_d2", "lgb_raw_l4", "realmlp_dig", "realmlp_raw", "glm_dig"):
        I.add("ss", m, o[m].values, t[m].values, "claimed")
    # 5 seeds of lgb_dig_s20 (bagged here on the logit scale, both sides alike) and its 10-fold version
    o, t = _csv_pair(I, k + "s6e11-fraud-seed-and-fold-averaging-measured")
    seeds = ["seed_42", "seed_1", "seed_2", "seed_3", "seed_4"]
    I.add("ss", "dig_seed5", np.mean([as_score(o[s].values) for s in seeds], 0),
          np.mean([as_score(t[s].values) for s in seeds], 0), "claimed")
    I.add("ss", "dig_fold10", o["fold10"].values, t["fold10"].values, "claimed (10 folds)")


def nilanjan(I):
    """96-key digit-trie members (nilanjansaha123 kernel output); test = full refit."""
    d = "k__nilanjansaha123__96-key-digit-trie-gpt-2-full-refit-hybrid"
    for m in ("glm_unified_96key", "lgb_unified_96key_bag", "lgb_unified_l7", "lgb_unified_s100_bag",
              "xgb_unified_96key_bag"):
        I.add("nl", m, _ld(d, "preds", f"{m}_oof.npy"), _ld(d, "preds", f"{m}_full.npy"), "claimed",
              {"test_kind": "refit"})


def subodh(I):
    """sometimessubodh: 12 single models (the stack_* pair is a stack: not imported). No fold ids shipped."""
    d = "sometimessubodh__ps6e11-dataset"
    for m in ("ada", "ada_fe", "cat", "cat_fe", "lgb", "lgb_fe", "mlp", "mlp_fe", "xg", "xg_fe"):
        I.add("sb", m, _ld(d, f"{m}_oof.npy"), _ld(d, f"{m}_preds.npy"), "claimed (no fold ids)")


def sk(I):
    """sk20220623: experiment library (the stacking_* pair is a stack: not imported). No fold ids shipped."""
    d = "sk20220623__s6e11-oof-predictions"
    for fo in sorted(glob.glob(os.path.join(PUB2, d, "oof_*.npy"))):
        m = os.path.basename(fo)[4:-4]
        if m.startswith("stacking"):
            continue
        I.add("sk", m, _ld(d, f"oof_{m}.npy"), _ld(d, f"pred_{m}.npy"), "claimed (no fold ids)")


def alex2(I):
    """alexchilton's 15 Nov update: one new member (CatBoost tuned, v25)."""
    d = "alexchilton__s6e11-oof-predictions"
    h = "336839113ad09b30"
    I.add("ac", f"catboost_tuned_{h[:6]}", _ld(d, f"oof_{h}.npy"), _ld(d, f"test_{h}.npy"), "claimed")


def gpu_dh(I):
    """dariushafshar's GPU members (16 Nov): from-scratch target-first digit LM, digit Transformer, CatBoost
    all-categorical. Same author and split as the golem library, whose fold file matches ours."""
    d = "dariushafshar__s6e11-gpu-oof-members"
    check_folds(_ld("dariushafshar__s6e11-golem-oof-library", "folds_seed42.npy"), I.folds, "gpu_dh")
    for m in ("gx_target_first_lm", "gx_digit_transformer", "gx_catboost_allcat"):
        I.add("dg", m, _ld(d, f"oof_{m}.npy"), _ld(d, f"test_{m}.npy"), "claimed (author's golem split = ours)")


def busya(I):
    """busyaprime's 52 own members (prefix bp; boosters early-stop on the scored fold, so their OOF is a little
    optimistic) and their TabM (prefix bpt; early stopping on an inner 10% of the training fold).
    Their kernel asserts the seed-42 folds against goodpjw2008's bank and masaya's fold_ids."""
    d = "busyaprime__s6e11-33-own-members"
    man = pd.read_csv(os.path.join(PUB2, d, "manifest.csv"))
    O, T = _ld(d, "oof.npy"), _ld(d, "test.npy")
    assert O.shape == (N_TR, len(man)) and T.shape == (N_TE, len(man)), (O.shape, T.shape, len(man))
    from sklearn.metrics import roc_auc_score
    for j, r in man.iterrows():
        a = roc_auc_score(I.y, O[:, j])
        assert abs(a - r.oof_auc) < 2e-5, f"busya column {j} AUC {a} != manifest {r.oof_auc} ({r['name']})"
        I.add("bp", r["name"], O[:, j], T[:, j], "claimed (kernel asserts seed-42 folds); early stop on scored fold",
              {"family": r.family, "seeds": int(r.seeds)})
    I.add("bpt", "tabm", _ld(d, "tabm_oof.npy"), _ld(d, "tabm_test.npy"), "claimed (kernel asserts seed-42 folds)")


def alex3(I):
    """alexchilton's 17 Nov update: three new members (v31, v32)."""
    d = "alexchilton_1117"
    man = json.load(open(os.path.join(PUB2, d, "oof_manifest.json")))
    for h, nm in (("3d3b857be7461ed5", "lgb4_jointglm_refit"), ("a275566d38126d4f", "catboost_tuned_v31"),
                  ("f9c597c5e452c78b", "lgb4_digit_gpt2tok")):
        I.add("ac", f"{nm}_{h[:6]}", _ld(d, f"oof_{h}.npy"), _ld(d, f"test_{h}.npy"), "claimed",
              {"desc": man[h]["name"], "their_auc": man[h]["oof_auc"]})


def nov18b(I):
    """Members found via dhananjayk2609's wide stack (18 Nov) that we had not imported. Only members whose fold
    predictions were NOT early-stopped on the scored fold: the boosters, FT-Transformer and residual MLP in these
    kernels all early-stop on the fold they score, so they are left out (same rule as busyaprime's x_bp__).
    All use StratifiedKFold(5, shuffle=True, random_state=42) in their code."""
    from sklearn.metrics import roc_auc_score
    # yekenot RealMLP (PyTorch port), fixed epochs, no early stopping
    d = "k__yekenot__realmlp-pytorch"
    o, t = pd.read_csv(os.path.join(PUB2, d, "oof_preds.csv")), pd.read_csv(os.path.join(PUB2, d, "submission.csv"))
    assert (o["id"].values == np.arange(N_TR)).all() and (t["id"].values == np.arange(N_TR, N_TR + N_TE)).all()
    I.add("ykp", "realmlp_pytorch", o["is_fraud"].values, t["is_fraud"].values, "claimed (code: SKF 5, seed 42)")
    # sidhaarthshree joint GLM (full-refit test)
    d = os.path.join("k__sidhaarthshree__100-self-trained", "preds")
    I.add("sid", "glm_joint", _ld(d, "glm_joint_oof.npy"), _ld(d, "glm_joint_full.npy"), "claimed (code: SKF 5, seed 42)")
    # mdmuqtadirfuad plain and joint GLMs on GPT-2 token keys (fold-mean test)
    d = "k__mdmuqtadirfuad__v2-gpt2-token-keys"
    for m in ("glm_s50", "jglm_s20"):
        I.add("muq", m, _ld(d, f"oof_{m}.npy"), _ld(d, f"test_{m}.npy"), "claimed (code: SKF 5, seed 42)")
    # maverickss26 GLMs: the author's logged fold AUCs equal ours on our folds (to 1e-9)
    d = os.path.join("k__maverickss26__gbdts-vs-ft", "exps")
    for m in ("glm_dig", "base_logreg"):
        me = json.load(open(os.path.join(PUB2, d, m, "meta.json")))
        o = _ld(d, m, "oof.npy").ravel()
        fs = [roc_auc_score(I.y[I.folds == k], o[I.folds == k]) for k in range(5)]
        assert np.abs(np.array(fs) - np.array(me["fold_scores"])).max() < 1e-6, (m, fs, me["fold_scores"])
        I.add("mav", m, o, _ld(d, m, "test.npy"), "verified (author fold AUCs match ours)")


def nov19(I):
    """19 Nov: megayak RealMLP (8 seeds, last epoch, nothing chosen on the scored fold), yekenot TabM (pytabkit,
    1 epoch, so the scored fold passed as val selects nothing), davutkursun GLM / XGB-on-GLM (early stopping on an
    inner 10% of the training fold; their fold column equals ours)."""
    d = "megayak__s6e11-realmlp-member"
    I.add("mg", "realmlp8", _ld(d, "mlp_oof.npy"), _ld(d, "mlp_test.npy"), "claimed (README: SKF 5, seed 42)")
    d = "k__yekenot__tabm-pytabkit"
    o, t = pd.read_csv(os.path.join(PUB2, d, "oof_preds.csv")), pd.read_csv(os.path.join(PUB2, d, "submission.csv"))
    assert (o["id"].values == np.arange(N_TR)).all() and (t["id"].values == np.arange(N_TR, N_TR + N_TE)).all()
    I.add("ykt", "tabm_1ep", o["is_fraud"].values, t["is_fraud"].values, "claimed (code: SKF 5, seed 42)")
    d = "k__davutkursun__one-model"
    s, ts = pd.read_csv(os.path.join(PUB2, d, "oof_single.csv")), pd.read_csv(os.path.join(PUB2, d, "test_single.csv"))
    b, tb = pd.read_csv(os.path.join(PUB2, d, "oof_xgb_glm_bag.csv")), pd.read_csv(os.path.join(PUB2, d, "test_xgb_glm_bag.csv"))
    for df in (s, b):
        assert (df["id"].values == np.arange(N_TR)).all()
        check_folds(df["fold"].values, I.folds, "davut")
    for df in (ts, tb):
        assert (df["id"].values == np.arange(N_TR, N_TR + N_TE)).all()
    I.add("dk", "glm", s["glm"].values, ts["glm"].values, "verified (fold column)")
    I.add("dk", "xgb_glm", s["xgb_glm"].values, ts["xgb_glm"].values, "verified (fold column)")
    I.add("dk", "xgb_glm_bag", b["pred"].values, tb["pred"].values, "verified (fold column)")


def nov24(I):
    """20-24 Nov: only members with nothing chosen on the scored fold. bizziberri GLM (their boosters early-stop on the
    fold), next2060 RealMLP (fixed 2 epochs; their GLM-boosts early-stop on the fold), megayak RealMLP 4 epochs.
    bizziberri and next2060 ship a fold column, checked against ours."""
    d = "bizziberri__digit-te-shallow-trees-oof"
    o, t = pd.read_csv(os.path.join(PUB2, d, "oof.csv")), pd.read_csv(os.path.join(PUB2, d, "test.csv"))
    assert (o["id"].values == np.arange(N_TR)).all() and (t["id"].values == np.arange(N_TR, N_TR + N_TE)).all()
    check_folds(o["fold"].values, I.folds, "bizziberri")
    I.add("bz", "glm", o["glm"].values, t["glm"].values, "verified (fold column)")
    d = "next2060__oof"
    o, t = pd.read_csv(os.path.join(PUB2, d, "oof.csv")), pd.read_csv(os.path.join(PUB2, d, "test.csv"))
    assert (o["id"].values == np.arange(N_TR)).all() and (t["id"].values == np.arange(N_TR, N_TR + N_TE)).all()
    check_folds(o["fold"].values, I.folds, "next2060")
    I.add("n26", "realmlp", o["realmlp"].values, t["realmlp"].values, "verified (fold column)")
    d = "megayak_realmlp_1120"
    I.add("mg", "realmlp4ep", _ld(d, "mlp4_oof.npy"), _ld(d, "mlp4_test.npy"), "claimed (README: SKF 5, seed 42)")


PUB3 = os.path.join(ROOT, "external", "pub3")
SAMET_SKIP = ("distill", "pseudo", "_pl_", "stack", "10f_")  # teacher / pseudo-label leaks, a blend, 10-fold split


def nov29(I):
    """24-29 Nov banks never checked before (all untrusted downloads, arrays only).
    sametsssx own members: fold file shipped and checked; distilled, pseudo-labelled, 10-fold and stacked members
    skipped (their targets or splits carry other folds' labels). wenimohamed BPE pack and dimitriostsiakoulias 16
    models: shared folds claimed (mathsonchain reproduced dimitrios's stack on the shared folds). xiffly: 20-fold
    split with inner-split early stopping (honest, but not our split)."""
    d = os.path.join(PUB3, "sametsssx__s6e11-own-oof-members")
    check_folds(np.load(os.path.join(d, "folds.npy"), allow_pickle=False), I.folds, "sametsssx")
    for f in sorted(glob.glob(os.path.join(d, "oof_*.npy"))):
        nm = os.path.basename(f)[4:-4]
        if any(s in nm for s in SAMET_SKIP):
            continue
        I.add("sm", nm, np.load(f, allow_pickle=False), np.load(os.path.join(d, f"test_{nm}.npy"), allow_pickle=False),
              "verified (folds.npy)")
    d = os.path.join(PUB3, "wenimohamed__s6e11-diverse-bpe-realmlp-tabm-oof-pack")
    for f in sorted(glob.glob(os.path.join(d, "oof_weni_*.npy"))):
        nm = os.path.basename(f)[9:-4]
        I.add("wm", nm, np.load(f, allow_pickle=False),
              np.load(os.path.join(d, f"test_weni_{nm}.npy"), allow_pickle=False), "claimed (model_summary: SKF 5)")
    d = os.path.join(PUB3, "dimitriostsiakoulias__s6e11-fraud-stack-oof-test-predictions")
    for f in sorted(glob.glob(os.path.join(d, "oof_m*.npy"))):
        nm = os.path.basename(f)[4:-4]
        I.add("dt", nm, np.load(f, allow_pickle=False), np.load(os.path.join(d, f"test_{nm}.npy"), allow_pickle=False),
              "claimed (reproduced on shared folds by mathsonchain)")
    for f in sorted(glob.glob(os.path.join(PUB3, "xiffly__s6e11-eleven-models-oof-0-951227", "**", "predictions.npz"),
                              recursive=True)):
        z = np.load(f, allow_pickle=False)
        nm = os.path.basename(os.path.dirname(os.path.dirname(f)))[3:] if "predictions" in os.path.dirname(f) \
            else os.path.basename(os.path.dirname(f))[3:]
        I.add("xf", nm, z["oof_margin"], z["test_margin"], "different split (20 folds, inner-split early stop)")


def nov29b(I):
    """davutkursun GPT-2 target-first LM (TPU, seed 2027, fixed 8 epochs after a 60-epoch replica stage on the
    original data, K_OOF 32 / K_TEST 16). Per-fold val_idx shipped: each must equal our fold k exactly."""
    d = os.path.join(PUB3, "k__davutkursun__gpt2-storyteller-s2027", "parts")

    def llr(f):  # [n, K, 2] log-likelihoods under label 0 / 1 -> log-sum-exp over orders, label-1 minus label-0
        a = np.load(os.path.join(d, f), allow_pickle=False).astype(np.float64)
        assert a.ndim == 3 and a.shape[2] == 2
        m = a.max(1, keepdims=True)
        lse = (m + np.log(np.exp(a - m).sum(1, keepdims=True)))[:, 0, :]
        return lse[:, 1] - lse[:, 0]

    oof, test = np.full(N_TR, np.nan), []
    for k in range(5):
        idx = np.load(os.path.join(d, f"gpt2tf_f{k}_val_idx.npy"), allow_pickle=False).astype(np.int64)
        assert np.array_equal(np.sort(idx), np.where(I.folds == k)[0]), f"davut LM fold {k} rows differ from ours"
        oof[idx] = llr(f"gpt2tf_f{k}_oof_scores.npy")
        test.append(llr(f"gpt2tf_f{k}_test_scores.npy"))
    assert np.isfinite(oof).all()
    I.add("dkl", "gpt2_s2027_8ep", oof, np.mean(test, 0), "verified (per-fold val_idx)")


SOURCES = {"good_bank": good_bank, "good_art": good_art, "alex": alex, "sadam": sadam,
           "masaya_tabpack": masaya_tabpack, "malyshev": malyshev, "wguesdon": wguesdon, "queyrusi": queyrusi,
           "lms": lms, "q17": q17, "sovereign": sovereign, "megayak": megayak, "lazyyeou": lazyyeou,
           "yekenot": yekenot, "golem": golem, "mathson": mathson, "sameer": sameer, "nilanjan": nilanjan,
           "subodh": subodh, "sk": sk, "alex2": alex2, "gpu_dh": gpu_dh, "busya": busya, "alex3": alex3,
           "nov18b": nov18b, "nov19": nov19, "nov24": nov24, "nov29": nov29, "nov29b": nov29b}
# sources added after the first pool (2026-11-06)
NEW = ["lms", "q17", "sovereign", "megayak", "lazyyeou", "yekenot", "golem", "mathson", "sameer", "nilanjan",
       "subodh", "sk", "alex2"]
# sources added 2026-11-18
NEW3 = ["gpu_dh", "busya", "alex3"]
# sources added 2026-11-18 evening (found via dhananjayk2609's wide stack)
NEW4 = ["nov18b"]
NEW5 = ["nov19"]
NEW6 = ["nov24"]

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", default=list(SOURCES))
    a = ap.parse_args()
    I = Importer()
    for s in a.only:
        before = I.n
        SOURCES[s](I)
        print(f"== {s}: {I.n - before} members", flush=True)
    print("total imported:", I.n)
