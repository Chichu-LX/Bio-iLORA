#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/project_env.sh
if [[ -z "${PYTHON:-}" ]]; then
  if [[ -x /root/anaconda3/envs/dti_dta/bin/python ]]; then
    PYTHON=/root/anaconda3/envs/dti_dta/bin/python
  else
    PYTHON=python3
  fi
fi
exec "$PYTHON" -m bio_ilora.download_assets "$@"
