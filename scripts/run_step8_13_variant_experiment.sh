#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/project_env.sh

VARIANT="${VARIANT:-v1_baseline}"
RESULT_DIR="${RESULT_DIR:-results/step8_13_${VARIANT}}"
GPU_LIST="${GPU_LIST:-0}"
MAX_STEPS="${MAX_STEPS:-40000}"
BATCH_SIZE="${BATCH_SIZE:-16}"
NUM_WORKERS="${NUM_WORKERS:-2}"
YAMANISHI_REPEAT="${YAMANISHI_REPEAT:-10}"
DRUG_EMBEDDING_NPZ="${DRUG_EMBEDDING_NPZ:-data/04_features/embeddings/bio_ilora_drug_prefix_embeddings.npz}"
TARGET_EMBEDDING_NPZ="${TARGET_EMBEDDING_NPZ:-data/04_features/embeddings/bio_ilora_target_prefix_embeddings.npz}"
EMBEDDING_ARGS=()
if [[ "$VARIANT" != "v1_baseline" ]]; then
  if [[ ! -f "$DRUG_EMBEDDING_NPZ" || ! -f "$TARGET_EMBEDDING_NPZ" ]]; then
    echo "$VARIANT requires complete frozen prefix embedding caches." >&2
    echo "Missing: $DRUG_EMBEDDING_NPZ or $TARGET_EMBEDDING_NPZ" >&2
    exit 2
  fi
  EMBEDDING_ARGS=(
    --drug-embedding-npz "$DRUG_EMBEDDING_NPZ"
    --target-embedding-npz "$TARGET_EMBEDDING_NPZ"
  )
fi

if [[ -z "${PYTHON:-}" ]]; then
  if [[ -x /root/anaconda3/envs/dti_dta/bin/python ]]; then
    PYTHON=/root/anaconda3/envs/dti_dta/bin/python
  else
    PYTHON=python3
  fi
fi

IFS=',' read -r -a GPU_ARRAY <<< "$GPU_LIST"
NPROC="${NPROC_PER_NODE:-${#GPU_ARRAY[@]}}"

export CUDA_VISIBLE_DEVICES="$GPU_LIST"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export TOKENIZERS_PARALLELISM=false

Y="data/06_external/step7/yamanishi_08_warm_train.jsonl.gz"
TRAIN_PATHS="data/05_splits/step7/unified_train.jsonl.gz"
for _ in $(seq 1 "$YAMANISHI_REPEAT"); do
  TRAIN_PATHS="${TRAIN_PATHS},${Y}"
done

mkdir -p "$RESULT_DIR"

"$PYTHON" -m torch.distributed.run \
  --standalone \
  --nnodes=1 \
  --nproc_per_node="$NPROC" \
  -m bio_ilora.train_step7 \
  --mode train-real \
  --model-variant "$VARIANT" \
  "${EMBEDDING_ARGS[@]}" \
  --data-paths "$TRAIN_PATHS" \
  --output-dir "$RESULT_DIR" \
  --batch-size "$BATCH_SIZE" \
  --num-workers "$NUM_WORKERS" \
  --max-steps "$MAX_STEPS" \
  --log-every "${LOG_EVERY:-100}" \
  --save-every "${SAVE_EVERY:-5000}" \
  --repeat-data \
  --d-model "${D_MODEL:-256}" \
  --layers "${LAYERS:-4}" \
  --heads "${HEADS:-8}" \
  --dropout "${DROPOUT:-0.1}" \
  --num-lora-experts "${NUM_LORA_EXPERTS:-4}" \
  --latent-graph-dim "${LATENT_GRAPH_DIM:-64}" \
  --lr "${LR:-8e-5}" \
  --weight-decay "${WEIGHT_DECAY:-1e-4}" \
  --lambda-dti "${LAMBDA_DTI:-0.6}" \
  --lambda-dta "${LAMBDA_DTA:-0.4}" \
  --lambda-latent "${LAMBDA_LATENT:-1e-3}"

EVAL_GPU="${EVAL_GPU:-0}"
CUDA_VISIBLE_DEVICES="$EVAL_GPU" "$PYTHON" -m bio_ilora.evaluate_step7 \
  --checkpoint "$RESULT_DIR/latest_model.pt" \
  --data-paths data/05_splits/step7/unified_valid.jsonl.gz \
  --output "$RESULT_DIR/eval_unified_valid.json" \
  "${EMBEDDING_ARGS[@]}" \
  --device cuda:0 \
  --batch-size "${EVAL_BATCH_SIZE:-64}" \
  --num-workers 0 \
  --max-samples 0

CUDA_VISIBLE_DEVICES="$EVAL_GPU" "$PYTHON" -m bio_ilora.evaluate_step7 \
  --checkpoint "$RESULT_DIR/latest_model.pt" \
  --data-paths data/06_external/step7/yamanishi_08_warm_test.jsonl.gz \
  --output "$RESULT_DIR/eval_yamanishi_warm_test.json" \
  "${EMBEDDING_ARGS[@]}" \
  --device cuda:0 \
  --batch-size "${EVAL_BATCH_SIZE:-64}" \
  --num-workers 0 \
  --max-samples 0

CUDA_VISIBLE_DEVICES="$EVAL_GPU" "$PYTHON" -m bio_ilora.evaluate_step7 \
  --checkpoint "$RESULT_DIR/latest_model.pt" \
  --data-paths data/06_external/step7/csar_nrc_hiq_dta_test.jsonl.gz \
  --output "$RESULT_DIR/eval_csar_dta_test.json" \
  "${EMBEDDING_ARGS[@]}" \
  --device cuda:0 \
  --batch-size "${CSAR_EVAL_BATCH_SIZE:-64}" \
  --num-workers 0 \
  --max-samples 0

"$PYTHON" data_process/07_split_builders/write_step7_report.py --result-dir "$RESULT_DIR"
