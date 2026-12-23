#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="${PROJECT_DIR:-/root/dti-dta}"
PY="${PY:-/root/anaconda3/envs/dti_dta/bin/python}"
BASE_PRED="${BASE_PRED:-results/step31_oof_rdk_esm_pca256/predictions.npz}"
N_JOBS="${N_JOBS:-8}"

cd "$PROJECT_DIR"
source scripts/project_env.sh
mkdir -p logs results/current_best_dti_davis_patch

"$PY" -m strong_baselines.source_oof_svd_lgbm \
  --project-dir "$PROJECT_DIR" \
  --output-dir results/current_best_dti_davis_patch \
  --base-pred "$BASE_PRED" \
  --source davis \
  --modes signed,affinity_signed \
  --ranks 8,12,16,24,32,48 \
  --folds 5 \
  --n-iter 7 \
  --model-name cat_deep1500 \
  --blend-weight 1.0 \
  --n-jobs "$N_JOBS" \
  --include-id-cats
