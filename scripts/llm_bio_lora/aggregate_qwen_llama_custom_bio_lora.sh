#!/usr/bin/env bash
set -euo pipefail

ROOT="${ROOT:-$(cd "$(dirname "$0")/../.." && pwd)}"
cd "$ROOT"
source scripts/project_env.sh
PY="${PY:-$PYTHON}"
"$PY" -m llm_bio_lora.aggregate_results
