# Playground S6E11: Predicting Credit Card Fraud (strategy)

*Written 2026-11-06 (day 6 of 30). Sources: competition data, my own EDA and baseline runs (`eda/`), S6E11 discussions and public notebooks, and the 1st-place writeups from S6E10, S6E9 and S6E3.*

---

## 1. Competition facts

| | |
|---|---|
| Task | Binary, predict `is_fraud` probability |
| Metric | ROC AUC |
| Timeline | 2026-11-01 → **2026-11-30 23:59 UTC** (merger deadline is the same day) |
| Limits | 10 submissions per day, teams of up to 3 |
| Train | 699,960 rows × 24 features; **1.67 % fraud** (11,689 positives) |
| Test | 299,984 rows. The public LB scores about 20 % (~60k rows, ~1,000 positives) |
| Features | 13 numeric, 6 boolean flags, 5 categoricals (`merchant_category`, `card_type`, `auth_method`, `channel`, `device_type`) |
| Data quality | No nulls, no duplicate rows. Train and test match closely (KS ≤ 0.004 on every numeric column) |
| You | Currently ranked 72 |

**Public LB noise.** Resampling the public split shows one submission moves about **±0.003 (1 sd)**, while most real gains are 0.0002–0.0015. **Choose finals by CV, not public LB.** In S6E9 the winner was 3rd on public and 1st on private.

## 2. Where the data comes from

- **Original dataset:** [`uditjain13/credit-card-fraud-detection-2026`](https://www.kaggle.com/datasets/uditjain13/credit-card-fraud-detection-2026), confirmed by the link on the competition's Data page. It has 20,000 rows, the same 24 features and 1.695 % fraud, under CC0. It is now in `data/original/`. The original is **itself synthetic**: odd pairs such as POS + Windows PC or Online + POS Terminal already occur in it.
- **How Kaggle made train and test:** the S6E10 winner showed that recent Playground data is produced by **GReaT** (Borisov et al., 2023). A GPT-2 model is fine-tuned on the original rows written as text (`"column is value, …"`, in random column order). It then samples new rows token by token, **writing the label first**, at temperature ~0.7 with top-k 50. This explains the artifacts below:
  - **Numbers carry digit- and token-level signal.** GPT-2 writes a number one token at a time, so integer part, tenths, cents and leading digits each carry their own fraud rate. Digit-key target encodings are the largest single feature gain in S6E11 (+0.0015).
  - **Each value has its own fraud rate.** `account_balance_usd` scores 0.506 univariate AUC, yet its per-value target encoding helps. 15 % of train balances never occur in the original.
  - **No copied rows.** 0 train or test rows exactly match an original row.
- **Original vs synthetic, from my runs** (`eda/orig_compare_results.txt`):

| feature | AUC in original | AUC in train | what changed |
|---|---|---|---|
| merchant_risk_score | 0.713 | 0.749 | stronger |
| auth_method | 0.634 | 0.687 | stronger |
| customer_age | 0.544 | **0.625** | much stronger (18–25: 0.41 % vs 1.44 % fraud) |
| time_of_day_hour | 0.569 | **0.500** | night-time signal lost |
| ip_country_mismatch | 0.607 | 0.573 | weaker |

  There is also a "merchant-risk paradox": scores of 70–80 have 15.5 % fraud, while 80–90 have only 4.1 %. Trees and per-value TE handle this; a linear term does not.
- **The original labels follow an almost logistic formula.** On the 20k original rows, logistic regression beats LightGBM (0.944 vs 0.930). A model trained only on the original scores 0.92–0.93 AUC on train. This is why **very shallow trees (3–4 leaves)** and **GLMs** do well here.
- **Appending the original rows as extra training data did not help** (LGBM CV 0.94576 with them vs 0.94587 without). Use the original for priors, features and GPT-2 pretraining instead.

## 3. What past winners did

| Comp | Result | Core of the solution |
|---|---|---|
| **S6E10** Airline (Oct 2026) | 1st, Chris Deotte | A **GPT-2 "Storyteller" classifier**: fine-tune GPT-2 on the original (GReaT replica, 60 epochs), then on train rows with the **label first** and features in random order. Score each row once as fraud and once as not-fraud, take the log-sum-exp over ~30 feature orders, and convert with Bayes' rule. This one model tied a stack of 245 public pairs. The final model was an L2 logistic stack on logits over 245 public OOF/test pairs, 9 tabular foundation models and about 10 GPT variants (the GPT models carried ~80 % of the weight). |
| **S6E9** EV purchases (Sep 2026) | 1st | A 60-model stack (XGBoost, RealMLP, TabM, MLPs, linear models, ports of public models) combined by a cuML logistic regression on logits. **Every model used one shared fold file.** Diversity rule: keep a model only if its AUC is high **and** it is less than 0.99 correlated with the stack. Trust CV. |
| **S6E3** Churn (Mar 2026) | 1st | **KGMON playbook:** EDA → baselines → heavy feature engineering → hill climbing → stacking → pseudo-labels. The feature engineering included snapping values to the nearest original value, digit and decimal extraction, nested target encoding (mean, std and quantiles), multi-scale binning, categorical bigrams, frequency encoding, nearest-original-row lookup and "radix" keys (numeric × categorical as one integer). It ended as a 4-level stack of about 150 models selected from 850. |

All of Chris Deotte's code for S6E3–S6E10 is open source: <https://github.com/cdeotte/kaggle-playground-solutions> (about 500 models). Port from it rather than writing pipelines from scratch.

## 4. State of the art in S6E11 so far (day 6)

Score ladder on `StratifiedKFold(5, shuffle=True, random_state=42)`, from Yash Teotia's thread:

| step | CV AUC | gain |
|---|---|---|
| Logistic regression on raw columns | 0.94187 | |
| LightGBM, 31 leaves | 0.94663 | +0.0048 |
| LightGBM, **4 leaves** | 0.94771 | +0.0011 |
| + **per-value target encoding** (nested out-of-fold) | 0.94884 | +0.0011 |
| + **digit keys** (int, int/10, tenths, cents, leading digits) | 0.95031 | +0.0015 |
| + seed bagging of the encodings | 0.95051 | +0.0002 |
| + **GLM-offset boosting** (4-leaf trees with `init_score` set to the logistic regression's logit) | 0.95106 | +0.0006 |
| + pooled stack with 72 public same-fold models | **0.95214** (public 0.95200) | +0.0011 |

- **Best public LB: 0.95239** (goodpjw2008, Part 10).
- **Public GPT-2 target-first OOF** (masayakawamata): CV only 0.9500 alone, but it is **the most valuable stack member**. Removing it costs −0.0004, more than all 70 other members together. It took ~60 GPU-hours to train and ~60 more to score.
- **What did not help:** XGBoost alongside LightGBM (rank correlation 0.997), TabPFN in the stack (Part 8), 10-fold members, soft-label encodings, and deep trees (31 or more leaves).
- **Leakage trap:** target encoding fitted on the full train before splitting gives a fake 0.981 on a fold. Fit the encodings inside each fold with an inner K-fold.
- My own reproduction: raw LightGBM (31 leaves) scored 5-fold CV **0.94587** (`eda/orig_compare.py`), which matches the ladder.

## 5. Plan

### Phase 0: Infrastructure (Nov 6–7)
1. **Folds:** save `folds.npy` from `StratifiedKFold(5, shuffle=True, random_state=42)` on `train.csv` row order. This **must** match the community split so you can stack public OOFs. Assert that each imported OOF's fold assignment matches.
2. **Prediction store:** for every model, save `oof_<name>.npy` and `test_<name>.npy` as **logits**, plus a small JSON manifest (CV, params, features).
3. **Notes files:** `progress.md` (scores), `discoveries.md` (what worked and why) and `closed_ideas.md` (what not to retry). If you work with AI agents, these are the hand-off between sessions.
4. **Compute:** this machine has **no GPU** (8 CPUs, CPU-only torch). Run GBDTs and GLMs locally, and send RealMLP, TabM and any GPT-2 work to Kaggle GPU notebooks (30 h/week) or rented cloud GPUs.

### Phase 1: Strong self-trained core (Nov 7–12). Target CV ≥ 0.9510
Features (build once, cache):
- **Per-value nested out-of-fold TE** for *every* column, numerics included (inner 5-fold, smoothing ~20 toward the prior), plus count/frequency encoding.
- **Digit keys** for each float or wide-range integer (`amount_usd`, `account_balance_usd`, `hours_since_last_txn`, `distance_from_home_km`, `velocity_score`, `merchant_risk_score`): `int(x)`, `int(x/10)`, `int(x/100)`, tenths, cents, leading 1–2 digits, digit count. Also try **GPT-2 token keys**: split `str(x)` with the GPT-2 tokenizer and use each token position as a category. Target-encode all of these out of fold.
- **Original priors:** smoothed per-value fraud rate from the original (no leakage risk), a logistic regression fitted on the original used as a logit feature, and snap features (nearest original value plus distance) for balance and amount.
- **Pair keys:** `auth_method × cvv_retry_count`, `merchant_category × auth_method`, `merchant_category × merchant_risk_score bin`, `is_foreign × ip_country_mismatch`, and similar. These help the GLM more than the trees.

Models (all on the shared folds, 3–5 seed bags):
- LightGBM, XGBoost and CatBoost with **3–4 leaves** (depth 2), lr ~0.03, `min_child_samples` ~100, early stopping. One discussion reports CatBoost > LightGBM > XGBoost on raw features in every fold.
- **GLM** on the TE logits, splines and one-hot features (`solver="newton-cholesky"`; check `n_iter_` for convergence).
- **GLM-offset boosting:** LightGBM with `init_score` set to the GLM's out-of-fold logit, so the trees fit only the residual.
- **EBM** (InterpretML), which is additive and suits a near-logistic target.
- **RealMLP / TabM** (pytabkit) with the TE features as inputs (on a Kaggle GPU).

### Phase 2: Diverse members (Nov 10–22)
Diversity, not single-model CV, is what moves a stack now. Keep a model if CV is ≥ 0.945 **and** its rank correlation with the current stack is below 0.99.
1. **GPT-2 target-first (Storyteller)**, the highest-value idea in the last two winning solutions. Full 5-fold training cost ~120 GPU-hours publicly, so:
   - **use the public OOF** (`masayakawamata/s6e11-gpt2-target-first-oof`) right away, and
   - if you have a cloud GPU budget, train **one variant that differs from it** (target-anywhere, GPT-2 medium, a different seed, or more scoring orders). Code to start from: <https://github.com/Matapanino/s6e11-gpt2-target-first> and Chris's S6E10 folder.
   - The cheaper alternative is the **target-last (Detective)** GPT-2: one forward pass per row, ~0.001 weaker in S6E10, but still a different view of the data.
2. **Tabular foundation models:** TabPFN-3.5 and TabICL on raw plus digit features. They added little here so far, so give them low priority.
3. **Character or digit CNN** over the string form of the numbers (queyrusi's public notebook, LB 0.95226).
4. **Different feature views:** trees on raw features only, trees on TE features only, and models with different TE smoothing.

### Phase 3: Stacking (Nov 18–28)
- **Pool public same-fold OOF/test pairs** with your own: goodpjw2008's artifacts dataset, masayakawamata's GPT-2 and LogReg/XGB members, yashteotia, megayak, lazyyeou, Malyshev Danil and others. Check every pair's fold IDs.
- **Meta-model:** L2 logistic regression (C≈1) on clipped logits. Fit it on 4 folds and score the 5th; average the 5 fold models for test. Report **nested CV** (the meta-model never sees the fold it is scored on).
- Also try hill climbing or forward selection on ranks, and a 2-level stack (shallow GBDT on OOFs, then LR) as alternatives. Keep whichever has the best nested CV.
- Rank-mean "fusion" with other people's public submission files gives tiny, unverifiable public-LB gains. Use it at most for the second final pick.

### Phase 4: Final selection (Nov 28–30)
- **Pick 1:** the best nested-CV stack.
- **Pick 2:** a robust alternative, for example the largest stack with near-equal CV, or Pick 1 rank-averaged with a strong, uncorrelated variant.
- Treat any public-LB difference below ~0.0005 as noise. Merge teams before Nov 30 if you plan to.

## 6. Do / don't checklist
- ✅ Fit every target encoding inside each fold (nested). ✅ Use the shared seed-42 folds. ✅ Store logits. ✅ Bag seeds. ✅ Very shallow trees. ✅ Use the original for priors and pretraining.
- ❌ Appending original rows raw (no gain) ❌ Deep trees ❌ XGBoost that duplicates LightGBM ❌ Target encoding fitted on the full train ❌ Choosing finals by public LB ❌ Spending a submission to test a gain below 0.0005.

## 7. Files in this folder
- `data/` holds the competition CSVs; `data/original/` holds the source dataset.
- `eda/eda.py` gives univariate AUCs, categorical fraud rates and train/test KS.
- `eda/orig_compare.py` and `eda/orig_compare_results.txt` hold the original-vs-synthetic comparison and the LightGBM baseline (CV 0.94587).
