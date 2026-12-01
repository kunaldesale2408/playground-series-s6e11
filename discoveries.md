# Discoveries (what worked and why)

- Original dataset = `uditjain13/credit-card-fraud-detection-2026` (20k rows, 1.695 % fraud, itself synthetic).
- Train/test generated GReaT-style by GPT-2 from the original: numbers are written as text tokens, so digit / token
  keys and per-value target encodings carry signal that smooth functions of the number cannot.
- Floats are written in Python repr (trailing zeros dropped: `3233.0`, `1.2`), so digit keys are built from the raw CSV
  text, not from parsed floats. GPT-2 tokenises ` 1269.35` as [` 12`, `69`, `.`, `35`]: the integer part splits into
  tokens of up to 2–3 digits, the decimals are one token.
- Original labels are close to a logistic formula (LR beats LGBM on the original), so shallow trees and GLMs fit well.
- Appending the 20k original rows to training gives no gain (0.94576 vs 0.94587).
- Signal shifts vs original: customer_age much stronger (AUC 0.544 → 0.625), time_of_day_hour gone (0.569 → 0.500).
- Nested OOF per-value TE (103 deduped keys: raw text, digit/position keys, GPT-2 token keys, pairs) + original
  priors + counts lifts 4-leaf LGBM from 0.94745 (raw) to 0.95006 (+0.0026).
- A plain logistic regression on the TE logits + original priors + flags + splines (0.95012) is as good as the tuned
  GBDTs and trains in 2 minutes: the encodings already carry nearly all the signal.
- GLM-offset boosting (LGBM init_score = GLM logit, lr 0.02) is the best single member (0.95073, +0.0006 over either
  parent) and trains in ~10 min because trees only fit the GLM's residual (900–1500 rounds).
- Fold 4 is always the hardest (~0.945) and fold 2 the easiest (~0.955) across every model: fold-to-fold spread
  (~0.01) dwarfs model differences (~0.0005), so compare members fold by fold, not by CV alone.
- The public GPT-2 target-first OOF is the most valuable stack member (weight 1.23 vs ≤ 0.36 for ours; rank corr ~0.95
  with our trees). Adding it moves the stack 0.95086 → 0.95151. More text-model diversity is the main lever left.
- Pooling 158 public same-fold members with ours lifts the stack from 0.95151 to 0.95232 (all members) / 0.95245
  (25 forward-selected). Rank-logit inputs (logit of each member's own ECDF; test through the test ECDF) make
  probability, logit, rank and full-refit members stackable together. The meta C barely matters (0.01–1).
- Our 7 Phase 1 members add exactly nothing once the public pool is in (0.95232 with or without them): the pool
  already holds stronger versions of the same recipes (goodpjw2008 `gb_bag5` = 10-seed GLM-boost, CV 0.95151).
  New gains must come from views the public pool lacks, not from re-implementing public tabular recipes.
- Highest-weight pool members: the GPT-2 target-first OOF (≈1.0 standardised), sadamtorres' 10-fold GLM-boost pair,
  goodpjw2008 `gb_bag5`, TabPFN-3.5, queyrusi's digit CNN, RealMLP. Several near-collinear GLM/LGBM members take
  negative weights (normal for correlated inputs; CV is stable across C).
- A discriminative GPT-2 target-last classifier (124M, 1 epoch, fixed column order, raw CSV text) reaches only
  0.94479, 0.0052 below the generative target-first GPT-2 (in S6E10 the gap was ~0.001). Its errors differ (rank
  corr 0.928), but it is too weak to add to the pool (+0.00000). A diverse member must also be close in strength.
- (2026-11-15) The public board's 0.9539–0.9542 band is built by probing the public LB (goodpjw2008 "LM Ladder",
  Aman Atar 0.95390): along those steps OOF AUC falls while public rises. The best CV-backed public stack is
  goodpjw2008's 201-member wide LM stack, nested 0.952565. Community advice for finals: one CV pick + one public pick.
- (2026-11-15) Three new public target-first LMs (megayak 0.95043, goodpjw2008 GPT-2 seed 2026 0.95014, compact LM
  seed 7 0.94945) are the most useful new members: megayak's LM is the 2nd forward-selection pick after the best
  GLM-boost. With 98 new public members the selected stack reaches nested 0.95271–0.95278 (+0.0003 over pool_sel),
  ahead of the wide LM stack; blending the two adds nothing.
- (2026-11-15) stack_pool keeps the member matrix in float32 (rank-logits are float32 anyway) and standardises in
  float64: identical results, and ~270 members fit in the ~2 GB of free RAM on this machine.
- (2026-11-15) The high-cardinality numeric columns co-occur exactly as independence predicts: the generator does not
  copy fragments of rows, and there is no train/test "family" leak. Given the label the columns behave close to
  independently, which is why additive models on per-value / per-token encodings (GLM, GLM-boost) are this strong.
