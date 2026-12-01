# GPT-2 target-last member (Kaggle GPU kernel)

**What it is.** A pretrained GPT-2 (124M) reads each row as text built from the raw CSV strings
(`amount 61.16, hours 9.77, …, scam False`, about 90 tokens), so numbers split into the same tokens the GReaT
generator wrote. A linear head on the last token predicts fraud. Training runs 1 epoch per fold on the shared
`StratifiedKFold(5, shuffle=True, random_state=42)` split.

**Why.** The public GPT-2 member (masayakawamata) is a *generative target-first* model scored with Bayes' rule.
It is the single most valuable member of every stack (standardised weight ≈ 1.0 in `pool_sel`). This is a
*discriminative target-last* model on the same token view. It should be about 0.001 weaker on its own (as in
S6E10), but its errors should differ, which is what the stack needs.

**Cost.** One run on GPU T4 ×2 (`machine_shape: NvidiaTeslaT4`, internet on to fetch `openai-community/gpt2`).
Estimated 3–6 h of the 30 h weekly GPU quota. The log prints rows/s and an ETA every 500 steps. A time guard
stops before any fold that would not finish inside 11.3 h, and every finished fold is saved straight away.

## Run it

```bash
kaggle kernels push -p kaggle/gpt2_target_last
kaggle kernels status kunaldesale2408/s6e11-gpt-2-target-last
```

## Bring the results back

```bash
kaggle kernels output kunaldesale2408/s6e11-gpt-2-target-last -p external/gpt2_tl_run1
```

If all 5 folds finished, the kernel has already assembled `oof.npy`, `test.npy` and `fold_ids.npy` (logits):

```bash
python -I src/import_external.py gpt2_tl external/gpt2_tl_run1
python -I src/stack_pool.py --name pool_sel2 --select --C 0.03 --write
```

If the time guard stopped early, set the default `FOLDS` in `gpt2_target_last.py` to the missing folds (for
example `"3,4"`), push again, download into `external/gpt2_tl_run2`, then merge:

```bash
python -I src/merge_kernel_folds.py external/gpt2_tl external/gpt2_tl_run1 external/gpt2_tl_run2
python -I src/import_external.py gpt2_tl external/gpt2_tl
```

## Settings worth trying next (edit the defaults in `CFG`)
- `EPOCHS=2` if the monitor AUC is still rising at the end of epoch 1.
- `NEG_FRAC=0.5` halves training time (all frauds kept). This is the first thing to try if the run is too slow.
- `MODEL=openai-community/gpt2-medium` (355M) for a stronger, slower variant. Use `BS=32`.

## Checked locally
`SMOKE=1` (a tiny random GPT-2 on 3k rows, CPU) runs end to end. The kernel's `folds.npy` equals ours, and
`src/merge_kernel_folds.py` reproduces a known member's CV exactly.

## Result of run 1 (2026-11-06, default CFG)
All 5 folds in one run: 309 min on 2×T4, about 181 rows/s (61 min per fold). CV **0.94479** (folds .94404
.94451 .95070 .94635 .94078). That is 0.0052 below the public target-first GPT-2, not the 0.001 seen in S6E10.
Rank correlation with it is 0.928 (OOF), so the errors do differ. But adding it to the 25 `pool_sel` members
leaves the nested CV at 0.95245 (+0.00000). Imported as `ext_gpt2_tl`. Outputs are in `external/gpt2_tl_run1`.
