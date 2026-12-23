#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/project_env.sh
exec "$PYTHON" data_process/04_unified/build_unified_enhanced_dataset.py "$@"
