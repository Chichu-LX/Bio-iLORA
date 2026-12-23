#!/usr/bin/env bash
# Shared import path for the numbered src-layout model packages.

PROJECT_ROOT="${PROJECT_ROOT:-$(pwd)}"
if [[ ! -d "$PROJECT_ROOT/model/01_bio_ilora/src" ]]; then
  PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
fi
MODEL_SOURCE_PATHS="$PROJECT_ROOT/model/01_bio_ilora/src:$PROJECT_ROOT/model/02_llm_bio_lora/src:$PROJECT_ROOT/model/03_strong_baselines/src"
export PYTHONPATH="$MODEL_SOURCE_PATHS${PYTHONPATH:+:$PYTHONPATH}"
