#!/usr/bin/env bash
set -euo pipefail

ROOT="${ROOT:-/root/dti-dta}"
PY="${PY:-/root/anaconda3/envs/dti_dta/bin/python}"
cd "$ROOT"
source scripts/project_env.sh
"$PY" -m llm_bio_lora.aggregate_results
