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

GPU_LIST="${GPU_LIST:-0}"
IFS=',' read -r -a GPU_ARRAY <<< "$GPU_LIST"
NPROC="${NPROC_PER_NODE:-${#GPU_ARRAY[@]}}"

export CUDA_VISIBLE_DEVICES="$GPU_LIST"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export TOKENIZERS_PARALLELISM=false

exec "$PYTHON" -m torch.distributed.run \
  --standalone \
  --nnodes=1 \
  --nproc_per_node="$NPROC" \
  -m bio_ilora.train_step7 \
  --mode train-real \
  "$@"
