# Our own target-first LM (Kaggle GPU kernel)

**What it is.** GPT-2 small learns to write a row *after* its label, the way the generator did:
`[BOS, LABEL, COL_a, value tokens, COL_b, value tokens, ...]`, columns in a fresh random order every time, values as
their exact GPT-2 tokens, an END target closing each value. A row is scored under both labels and K column orders;
Bayes' rule gives the log-odds. Compact format: one learned token per column (about 66 tokens per row), and the
softmax covers only the ~1,400 value tokens that occur in the data.

**Why.** Target-first LMs are the only model type that keeps adding to the pooled stack (megayak's LM is the 2nd
forward-selection pick). Ours differs from the four public ones: our own code, no replica pretraining on the
original, and more column orders (10 per held-out row, 8 per test row per fold model = 40 for test; the public test
files use 4 per model). Our earlier GPT-2 was target-*last* (CV 0.94479, added nothing); this is the design that works.

**Parallelism.** On T4 x2 the script starts one worker per GPU (folds 0,2,4 on GPU 0; folds 1,3 on GPU 1). Every
finished fold is saved at once; a time guard stops before a fold that would not finish inside 11.3 h.

## Run it

Defaults live in `CFG` (script kernels cannot take env vars). `BENCH` > 0 runs fold 0 for that many steps and prints
throughput, a rough AUC and the estimated time per fold; set it back to `"0"` for the real run.

```bash
kaggle kernels push -p kaggle/lm_target_first
kaggle kernels status kunaldesale2408/s6e11-lm-target-first
kaggle kernels output kunaldesale2408/s6e11-lm-target-first -p external/lm_tf_run1
```

## Bring the results back

If all 5 folds finished, the kernel wrote `oof.npy`, `test.npy`, `fold_ids.npy` (log-odds):

```bash
python -I src/import_external.py lm_tf external/lm_tf_run1
```

If the time guard stopped early: set `FOLDS` in `CFG` to the missing folds, push again, download into
`external/lm_tf_run2`, then

```bash
python -I src/merge_kernel_folds.py external/lm_tf external/lm_tf_run1 external/lm_tf_run2
python -I src/import_external.py lm_tf external/lm_tf
```

`fold{k}_oof_ll.npy` / `fold{k}_test_ll.npy` keep the raw log-likelihoods per order and label, so the number of
orders used can be changed locally without the GPU.

## Checked locally
`SMOKE=1` (tiny random GPT-2, 3k rows, CPU) runs end to end and learns (monitor AUC 0.51 -> 0.61 in 2 epochs). Built
sequences decode back to the exact CSV text of train and test rows, and every target is the next value token or
END (0 errors).

## Result (2026-11-16)
Benchmark on P100 (T4 x2 sat in the queue and was dropped): train 200 rows/s, score 559 sequences/s, ~5.5 h per fold
at 2 epochs / 10 / 8 orders. Fold 0 at 1.5 epochs, 6 / 3 orders: AUC **0.94295** in 171 min (monitor 0.9407 after
epoch 1, 0.9431 after 1.5: still rising). Public LMs score 0.9475–0.9492 on the same rows. `src/lm_gate.py`: NO-GO
(weaker than every public LM; small nudges lose more than theirs; only +1.3 pts in a within-fold refit). Folds 1–4
were not run. Outputs in `external/lm_tf_f0`.
