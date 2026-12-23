#!/usr/bin/env bash
set -euo pipefail

ROOT="${ROOT:-/root/dti-dta}"
PYTHON="${PYTHON:-/root/anaconda3/envs/dti_dta/bin/python}"
LOG_DIR="${ROOT}/logs/experiments"
EXP_ENTITY_SCAN_LIMIT="${EXP_ENTITY_SCAN_LIMIT:-0}"
EXP_PAIR_SCAN_LIMIT="${EXP_PAIR_SCAN_LIMIT:-0}"

mkdir -p "${LOG_DIR}"
cd "${ROOT}"

echo "[run] root=${ROOT}"
echo "[run] python=${PYTHON}"
echo "[run] entity_scan_limit=${EXP_ENTITY_SCAN_LIMIT} pair_scan_limit=${EXP_PAIR_SCAN_LIMIT}"

for EXP_ID in 01 02 03 04 05 06 07 08 09 10; do
  LOG_FILE="${LOG_DIR}/experiment_${EXP_ID}_$(date +%Y%m%d_%H%M%S).log"
  echo "[run] START experiment ${EXP_ID}; log=${LOG_FILE}"
  EXP_ENTITY_SCAN_LIMIT="${EXP_ENTITY_SCAN_LIMIT}" \
  EXP_PAIR_SCAN_LIMIT="${EXP_PAIR_SCAN_LIMIT}" \
  "${PYTHON}" analysis/experiment_runner.py --root "${ROOT}" --experiment "${EXP_ID}" \
    2>&1 | tee "${LOG_FILE}"
  echo "[run] DONE experiment ${EXP_ID}"
done

echo "[run] ALL_EXPERIMENTS_DONE $(date '+%Y-%m-%d %H:%M:%S')"
