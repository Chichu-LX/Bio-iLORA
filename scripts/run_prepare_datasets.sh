#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/project_env.sh
exec "$PYTHON" data_process/02_prepare/prepare_bindingdb_pdbbind.py "$@"
