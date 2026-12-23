#!/usr/bin/env bash
# Shared import path for the numbered src-layout model packages.

PROJECT_ROOT="${PROJECT_ROOT:-$(pwd)}"
if [[ ! -d "$PROJECT_ROOT/model/01_bio_ilora/src" ]]; then
  PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
fi
MODEL_SOURCE_PATHS="$PROJECT_ROOT/model/01_bio_ilora/src:$PROJECT_ROOT/model/02_llm_bio_lora/src:$PROJECT_ROOT/model/03_strong_baselines/src"
export PYTHONPATH="$MODEL_SOURCE_PATHS${PYTHONPATH:+:$PYTHONPATH}"

# Respect the caller's interpreter. Preserve the original server default when present.
if [[ -z "${PYTHON:-}" ]]; then
  if [[ -x /root/anaconda3/envs/dti_dta/bin/python ]]; then
    PYTHON=/root/anaconda3/envs/dti_dta/bin/python
  else
    PYTHON=python3
  fi
fi
