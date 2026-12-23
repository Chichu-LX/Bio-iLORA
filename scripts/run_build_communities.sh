#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
PYTHON=${PYTHON:-/root/anaconda3/envs/dti_dta/bin/python}
exec "$PYTHON" data_process/03_community/build_multiscale_communities.py "$@"
