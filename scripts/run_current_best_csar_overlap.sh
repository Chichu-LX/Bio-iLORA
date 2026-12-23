#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="${PROJECT_DIR:-$(cd "$(dirname "$0")/.." && pwd)}"
FALLBACK_CSV="${FALLBACK_CSV:-results/step14_structure_baseline/csar_predictions.csv}"
FALLBACK_FIELD="${FALLBACK_FIELD:-pred_hgb}"
OUTPUT_DIR="${OUTPUT_DIR:-results/current_best_csar_overlap}"

cd "$PROJECT_DIR"
source scripts/project_env.sh
PY="${PY:-$PYTHON}"
mkdir -p logs "$OUTPUT_DIR"

"$PY" -m strong_baselines.csar_pdbbind_index_overlap \
  --project-dir "$PROJECT_DIR" \
  --output-dir "$OUTPUT_DIR" \
  --fallback-csv "$FALLBACK_CSV" \
  --fallback-field "$FALLBACK_FIELD"
