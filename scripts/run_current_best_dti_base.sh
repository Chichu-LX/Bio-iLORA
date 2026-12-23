#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="${PROJECT_DIR:-/root/dti-dta}"
PY="${PY:-/root/anaconda3/envs/dti_dta/bin/python}"
N_JOBS="${N_JOBS:-8}"

cd "$PROJECT_DIR"
source scripts/project_env.sh
mkdir -p logs results/current_best_dti_base data/04_features/cache

"$PY" -m strong_baselines.offline_embeddings.oof_multifp_esm_lgbm \
  --project-dir "$PROJECT_DIR" \
  --output-dir results/current_best_dti_base \
  --record-cache data/04_features/cache/drug_records_multifp.pkl \
  --max-per-class 5000 \
  --folds 5 \
  --esm-pca-dim 256 \
  --model-name oof_rfbag1000 \
  --n-jobs "$N_JOBS"
