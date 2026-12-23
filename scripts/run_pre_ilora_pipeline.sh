#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/project_env.sh
exec "$PYTHON" data_process/06_pipeline/run_pre_ilora_pipeline.py "$@"
