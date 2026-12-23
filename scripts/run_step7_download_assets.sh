#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/project_env.sh
exec "$PYTHON" -m bio_ilora.download_assets "$@"
