# Closed ideas (do not retry without a new reason)

| idea | result | source |
|---|---|---|
| Append original rows to training (raw) | −0.0001 CV | own run, eda/orig_compare.py |
| Deep trees (31+ leaves) | worse than 3–4 leaves by ~0.001 | community ladder + own baseline |
| Target encoding fitted on full train before splitting | leaks (fake 0.981 fold AUC) | community |
| XGBoost next to LightGBM on the same features | rank corr 0.997, adds nothing to stack | community |
| TabPFN in a strong stack | added nothing (goodpjw2008 Part 8) | community |
| GLM regularisation (C 0.05 vs 0.5) | identical CV 0.95012 | own run 2026-11-06 |
| Numeric splines in the TE GLM | +0.00005 only (0.95007 → 0.95012) | own run 2026-11-06 |
| Raw-view LGBM (no TE) as a stack member | weight ≈ 0 / negative once TE members exist | own run 2026-11-06 |
| Stacking on logit-ranks (`--rank`) instead of raw logits | same CV as raw logits | own run 2026-11-06 |
| CatBoost depth 3 on the te view | 0.94942, 2+ h on CPU, stack weight 0.15–0.19 | own run 2026-11-06 |
| Adding our Phase 1 tabular members to the public pool | 0.95232 with or without them | own run 2026-11-06 |
| Re-implementing public GBDT/GLM recipes to gain stack diversity | the public bank already holds them, bagged more | own run 2026-11-06 |
| Own GPT-2 (124M) target-last classifier, 1 epoch (`kaggle/gpt2_target_last`) | CV 0.94479, +0.00000 on `pool_sel` despite rank corr 0.928 with the public GPT-2; 5.2 GPU-h | own run 2026-11-06 |
| Rank-blending our stack with goodpjw2008's wide LM stack | best weight 0; held-out −0.5 pts, 0/5 folds up | own run 2026-11-15 |
| alexchilton "frozen public banks" as members | byte copies of megayak's GLM boosts + alex GLM; imported from primary sources instead | own check 2026-11-15 |
| "Sibling rows": generator copying row fragments, so rows sharing an exact value pair share a label | pair co-occurrence = independence expectation (e.g. amount×balance 0.066 vs 0.062); pair-TE AUC on seen rows ≈ 0.50; +28 pair-TE features on the stack −4.4 pts, 2/5 folds | own probe 2026-11-15 |
| Level-2 GLM-offset boosting: residual LightGBM on top of the linear stack (members + per-value rarity / in-original / count features) | −4.0 pts, 3/5 folds; early stopping at 40–190 rounds | own run 2026-11-15, `src/meta_boost.py` |
| Class-conditional GPT-2-token chain-rule model ("naive Bayes the generator's way", `src/train_tokennb.py`) | NB sum OOF 0.890–0.904, GLM on 24 per-column log-ratios 0.9460; +0.00001 → −1.3 pts on the stack, 2/5 folds | own run 2026-11-15 |
| Own target-first LM at a budget the quota allows (GPT-2 small, 1.5 epochs, no replica pretraining) | fold-0 AUC 0.94295 vs 0.9475–0.9492 for public LMs; most diverse LM (rank corr 0.937 with the stack) but only +1.3 pts in a within-fold refit; matching public quality needs ~8 epochs = 16–30+ P100 hours | own run 2026-11-16 |
| Own TabM on digit keys + exact-value cats + 21 in-fold TEs (`kaggle/tabm_digits`, 5 folds × 2 seeds, T4) | OOF 0.94824 (public busyaprime TabM 0.937), but +0.8 pts on pool_sel4 at C=0.1, 3/5 folds; best epochs 0–6. Redundant with the digit GBDT/GLM members; 98 GPU-min | own run 2026-11-18 |
| Public members whose boosters / NNs early-stop on the scored fold (busyaprime x_bp__, nirmalpatel02 GLM-boost, sidhaarthshree and mdmuqtadirfuad trees, maverickss26 GBDTs / FT-Transformer / residual MLP) | OOF optimistic, would inflate the stack's nested CV: excluded; only their GLMs / fixed-epoch models are imported (`import_pool.py` nov18b) | own check 2026-11-18 |
| More zero-fraud zones (numeric tails, single values, all column pairs incl. CSV number formats; nested: discover on 4 folds, score on the 5th) | −59 to −166 pts, 0/5 folds: new zones hold held-out frauds, each buried fraud costs 25–40 pts per fold. Only zone 1 (mrs < 13.1) and zone 2 exist | own run 2026-11-19 |
| Pushing zone rows to the very bottom | tail risk: −16 pts expected if the stack's own fraud probabilities in the zone were right; use a 2-logit (zone 1) / 1-logit (zone 2) shift instead (`src/zones.py` default) | own check 2026-11-19 |
| Own target-first GPT-2 LM (`kaggle/lm_colab`, `kaggle/lm_target_first`; 4 epochs, compact format, K_OOF 6) as a stack member | folds 0 / 3 / 4 AUC 0.94634 / 0.94894 / 0.94460, below the public LMs on every fold. Add-on to pool_sel6: stack fit on the other 2 of these folds, scored on the third: +4.1 / −3.4 / −1.3 (mean −0.2 pts); within-fold inner CV (4 splits) mean +9.0 / −1.6 / −1.4. Fold 0's gate GO was luck; folds 1–2 not run (fold-2 Kaggle job deleted while queued). ~10 Kaggle GPU h + 5 Colab h spent | own check 2026-11-25 |
| Probit-rank stacker inputs (sametsssx) instead of rank-logit | −0.2 pts, 1/5 folds on pool_sel6's members; both together +0.0 (3/5) | own check 2026-11-29 |
| xiffly's 11 members (20-fold split, honest inner early stop) on pool_sel7b | best single +1.0 (4/5), block of 11 −4.2 (0/5) | own check 2026-11-29 |
| Public-ladder files (0.957–0.958, goodpjw2008 step AG and continuations) as the CV pick | fitted to public rows; no OOF; replays ~200 pts below CV stacks (mathsonchain). Kept only as the hedge pick | 2026-11-29 |
