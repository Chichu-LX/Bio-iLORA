#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="${PROJECT_DIR:-$(cd "$(dirname "$0")/.." && pwd)}"
BASE_PRED="${BASE_PRED:-results/current_best_dti_base/predictions.npz}"
KIBA_PATCH="${KIBA_PATCH:-results/current_best_dti_kiba_patch/source_predictions_cat_regular2000.npz}"
DAVIS_PATCH="${DAVIS_PATCH:-results/current_best_dti_davis_patch/source_predictions_cat_deep1500.npz}"
OUTPUT_DIR="${OUTPUT_DIR:-results/current_best_dti}"

cd "$PROJECT_DIR"
source scripts/project_env.sh
PY="${PY:-$PYTHON}"
mkdir -p logs "$OUTPUT_DIR"

"$PY" -m strong_baselines.current_best_dti \
  --project-dir "$PROJECT_DIR" \
  --output-dir "$OUTPUT_DIR" \
  --base-pred "$BASE_PRED" \
  --patch "kiba:${KIBA_PATCH}:1.0" \
  --patch "davis:${DAVIS_PATCH}:1.0"
