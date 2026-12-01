# Kaggle Playground Series S6E11 — Predicting Credit Card Fraud

**Competition:** [Playground Series Season 6, Episode 11](https://www.kaggle.com/competitions/playground-series-s6e11)  
**Task:** Binary classification — predict whether a transaction is fraudulent  
**Metric:** ROC AUC  
**Team:** Kunal Desale

---

## Results

| Submission | Nested CV AUC | Public LB AUC |
|---|---|---|
| pool_sel7c_zs *(final CV pick)* | **0.95320** | **0.95324** |
| pool_sel7b_zs | 0.95316 | 0.95291 |
| pool_sel6_zs | 0.95305 | 0.95291 |

---

## Approach

### Data

The competition dataset is GReaT/GPT-2 generated tabular data (~700k training rows, ~300k test rows). The original source is [uditjain13/credit-card-fraud-detection-2026](https://www.kaggle.com/datasets/uditjain13/credit-card-fraud-detection-2026). The synthetic generation mechanism means certain feature engineering techniques — digit-level target encoding, per-value nested TE, shallow trees, and GPT-2 log-likelihood features — are especially effective.

### Cross-Validation

Community-standard folds: `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`.  
All member OOFs were verified to match these folds before stacking.

### Feature Engineering (`src/`)

- **Digit-level target encoding** — extracts signal from individual digits of numeric features
- **Nested target encoding** — per-value nested TE with regularisation
- **Shallow decision trees** (depth 3–4) on TE features
- **GLM-offset boosting** — LightGBM/XGBoost trees fitted on GLM residuals
- **Token log-likelihoods** — GPT-2 target-first LM scores (community and own runs)

### Stacking

Forward greedy selection on a subsample (all positives + 20% random negatives, `RandomState(0)`), followed by **rank-logit L2 Logistic Regression** (`C=1.0`, newton-cholesky solver) in a **nested 5-fold** scheme:

- OOF predictions: each fold's meta-model is trained on the other 4 folds
- Test predictions: mean of the 5 fold meta-models
- Input transform: `rank_logit` — rank-normalise each member's scores, then apply logit

The final stack (`pool_sel7c`) has **71 members** drawn from public community OOF banks (sametsssx, dimitriostsiakoulias, wenimohamed, davutkursun GPT-2 LM, megayak, goodpjw2008, and others).

### Zero-Fraud Zone Post-Processing (`src/zones.py`)

Two low-fraud feature regions were identified where the calibrated stack still assigns non-trivial fraud probability but ground-truth fraud rate is near zero:

| Zone | Condition | Logit shift |
|---|---|---|
| Zone 1 | `merchant_risk_score < 13.1` | −2 |
| Zone 2 | `velocity_score ≤ 4.1` AND `merchant_risk_score ≤ 20` | −1 |

Applied as soft logit shifts (not hard clamps) to avoid a tail loss from the ~3 genuine frauds expected in Zone 1. Gain: **+3.6 pts OOF, 5/5 folds**.

---

## Repository Structure

```
src/
  build_features.py      # Digit TE, nested TE, key extraction
  build_te.py            # Target encoding
  train_gbdt.py          # LightGBM / XGBoost / CatBoost training
  train_glm.py           # GLM baseline and GLM-offset boosting
  train_tokennb.py       # Token naive-Bayes LM features
  import_pool.py         # Import public OOF members into preds/
  stack_pool.py          # Greedy forward selection + nested LR stack
  refit_stack.py         # Refit a saved stack with member changes
  zones.py               # Zero-fraud zone post-processing
  common.py              # Shared utilities (AUC, fold loading, save_preds)
  lm_gate.py             # Gate check for own LM folds before committing GPU

kaggle/
  lm_target_first/       # Target-first GPT-2 LM kernel (Kaggle T4)
  lm_colab/              # Same LM for Google Colab
  tabm_digits/           # TabM on digit features (Kaggle T4)
  gpt2_target_last/      # Alternate GPT-2 target-last variant

submissions/             # All generated submission CSVs
artifacts/               # Fold assignments (folds.npy), feature metadata
```

> **Not in repo (too large):** `data/` (train/test CSVs), `preds/` (OOF/test arrays for all 71+ members), `external/` (downloaded public OOF banks).

---

## Key Findings

- **CV consistently matched public LB** at every step (pool_sel3 → pool_sel7c), confirming the nested CV estimate is reliable.
- **Stacker regularisation matters:** moving from C=0.03 → C=0.1 → C=1.0 each gave measurable gains, confirmed on the public board.
- **Fold-offset members** (members whose per-fold rank-logit means differ significantly) cause a falsely low drift ratio; dropping them improves stack stability without hurting CV.
- **Own GPT-2 LM was closed early:** fold-0 gate was luck (single-fold ±5–8 pt noise); cross-fold mean was −0.2 pts. Community LMs were strictly better.
- **Zone post-processing** gave a clean, reproducible +3.6 pt gain. Pushing Zone 1 to the absolute floor (−∞) has a −16 pt tail risk due to ~3 genuine frauds.
- **Selection-noise check:** comparing stacks on positives + negatives *outside* the selection subsample confirmed gains were not selection artefacts.

---

## Running the Stack

```bash
# 1. Build features (requires data/ and artifacts/)
python -I src/build_features.py
python -I src/build_te.py

# 2. Import public OOF members (requires external/ downloads)
python -I src/import_pool.py

# 3. Run greedy forward selection
python -I src/stack_pool.py --name my_stack --select --write --C 1.0

# 4. Apply zero-fraud zones
python -I src/zones.py my_stack --suffix zs

# 5. Refit with member changes
python -I src/refit_stack.py --base my_stack --name my_stack_v2 --drop x_weak --add x_new
```

---

## Dependencies

```
lightgbm xgboost catboost scikit-learn numpy pandas scipy
```

GPT-2 LM notebooks additionally require `transformers torch` (GPU recommended).
