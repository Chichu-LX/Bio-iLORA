#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/project_env.sh
exec "$PYTHON" data_process/01_download/server_download_datasets.py "$@"
