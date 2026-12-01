#!/usr/bin/env bash
# Phase 0-1 pipeline, in order. Run from the project root:  bash run_phase1.sh
set -e
mkdir -p logs
python -I src/make_folds.py                                  # artifacts/folds.npy (seed-42 community split)
python -I src/build_features.py > logs/build_features.log 2>&1   # artifacts/base.parquet, keys.npy
python -I src/build_te.py --seed 0 > logs/build_te_s0.log 2>&1   # artifacts/te/te_f{k}_s0.npy (nested OOF TE)
python -I src/import_external.py gpt2_masaya external/gpt2_masaya  # public GPT-2 target-first OOF

python -I src/train_gbdt.py --algo lgb --view te  --leaves 4 --name lgb_te4      > logs/lgb_te4.log 2>&1
python -I src/train_gbdt.py --algo lgb --view raw --leaves 4 --name lgb_raw4     > logs/lgb_raw4.log 2>&1
python -I src/train_gbdt.py --algo xgb --view te  --depth 2  --name xgb_te_d2    > logs/xgb_te_d2.log 2>&1
python -I src/train_gbdt.py --algo cat --view te  --depth 3 --lr 0.06 --l2 3 --name cat_te_d3 > logs/cat_te_d3.log 2>&1
python -I src/train_glm.py  --name glm_te                                         > logs/glm_te.log 2>&1
python -I src/train_gbdt.py --algo lgb --view te  --leaves 4 --init glm_te --name lgb_glmoff4 > logs/lgb_glmoff4.log 2>&1

python -I src/stack.py --name stack_self --all --no_ext --write
python -I src/stack.py --name stack_all  --all --write
