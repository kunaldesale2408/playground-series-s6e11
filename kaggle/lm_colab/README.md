# Our target-first LM on free Colab (fold 0 gate)

`s6e11_lm_colab.ipynb` (upload to Colab, T4 runtime, Run all) embeds `lm_colab.py`: the model and row format of
`kaggle/lm_target_first/lm_target_first.py`, made resumable for Colab disconnects:

* checkpoint (model, AdamW, GradScaler, step, torch RNG) to Drive every 15 min and at every epoch end;
* epoch order and per-step column orders come from fixed seeds, so a resumed run is bit-identical to an uninterrupted
  one (checked on CPU with a tiny GPT-2: identical weights and OOF after an interrupt at step 15 of 38);
* scoring saves every column order as it finishes;
* monitor AUC after every epoch in `fold0_monitor.csv` (the learning curve the 1.5-epoch Kaggle run never had).

Fold 0, 4 epochs, 6 / 3 orders: about 2.2M training rows + 3.5M scored sequences, ~4–5 T4 hours at the P100 rates
measured on Kaggle (200 rows/s, 559 sequences/s).

## Gate (before spending anything on folds 1–4)
Copy `fold0_oof.npy`, `fold0_idx.npy`, `fold0_test.npy`, `fold0_monitor.csv` into `external/lm_colab_f0/`, then

```bash
python -I src/lm_gate.py external/lm_colab_f0 --stack pool_sel6
```

Go only if fold-0 AUC is near the public LMs on the same rows (0.9475–0.9492) and the within-fold refit adds
clearly (several points, most inner folds up). Then folds 1–4 on Kaggle T4 x2 (two folds per GPU session), within the
remaining approved GPU hours.
