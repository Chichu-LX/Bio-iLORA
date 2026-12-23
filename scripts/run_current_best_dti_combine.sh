#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="${PROJECT_DIR:-/root/dti-dta}"
PY="${PY:-/root/anaconda3/envs/dti_dta/bin/python}"
BASE_PRED="${BASE_PRED:-results/step31_oof_rdk_esm_pca256/predictions.npz}"
KIBA_PATCH="${KIBA_PATCH:-results/step46_kiba_oof_svd_lgbm_idcats_extra/source_predictions_cat_regular2000.npz}"
DAVIS_PATCH="${DAVIS_PATCH:-results/step47_davis_oof_svd_lgbm_idcats_extra/source_predictions_cat_deep1500.npz}"
OUTPUT_DIR="${OUTPUT_DIR:-results/current_best_dti}"

cd "$PROJECT_DIR"
source scripts/project_env.sh
mkdir -p logs "$OUTPUT_DIR"

"$PY" -m strong_baselines.current_best_dti \
  --project-dir "$PROJECT_DIR" \
  --output-dir "$OUTPUT_DIR" \
  --base-pred "$BASE_PRED" \
  --patch "kiba:${KIBA_PATCH}:1.0" \
  --patch "davis:${DAVIS_PATCH}:1.0"
