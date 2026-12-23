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

SPLIT_DIR="data/05_splits/step7"
EXTERNAL_DIR="data/06_external/step7"
RESULT_DIR="results/step7_reliable"
DRUG_EMBEDDING_NPZ="${DRUG_EMBEDDING_NPZ:-data/04_features/embeddings/bio_ilora_drug_prefix_embeddings.npz}"
TARGET_EMBEDDING_NPZ="${TARGET_EMBEDDING_NPZ:-data/04_features/embeddings/bio_ilora_target_prefix_embeddings.npz}"
mkdir -p "$SPLIT_DIR" "$EXTERNAL_DIR" "$RESULT_DIR"

if [[ ! -f "$DRUG_EMBEDDING_NPZ" || ! -f "$TARGET_EMBEDDING_NPZ" ]]; then
  echo "Paper-aligned V4 training requires complete drug and target prefix caches." >&2
  echo "Missing: $DRUG_EMBEDDING_NPZ or $TARGET_EMBEDDING_NPZ" >&2
  exit 2
fi

if [[ ! -f "$SPLIT_DIR/unified_train.jsonl.gz" || ! -f "$SPLIT_DIR/unified_valid.jsonl.gz" ]]; then
  "$PYTHON" data_process/07_split_builders/build_step7_splits.py \
    --input data/03_processed/unified/enhanced_pair_multiscale_cross_graphs.jsonl.gz \
    --output-dir "$SPLIT_DIR"
fi

if [[ ! -f "$EXTERNAL_DIR/yamanishi_08_warm_train.jsonl.gz" || ! -f "$EXTERNAL_DIR/csar_nrc_hiq_dta_test.jsonl.gz" ]]; then
  "$PYTHON" data_process/07_split_builders/build_step7_external_tests.py \
    --project-dir . \
    --yamanishi-dir data/06_external/dtiam/yamanishi_08 \
    --csar-dir data/06_external/csar/CSAR_NRC_HiQ_Set \
    --output-dir "$EXTERNAL_DIR" \
    --device cuda:0 \
    --negative-ratio 10 \
    --fold 0 \
    --topk 16
fi

TRAIN_PATHS="$SPLIT_DIR/unified_train.jsonl.gz,$EXTERNAL_DIR/yamanishi_08_warm_train.jsonl.gz"
"$PYTHON" -m torch.distributed.run \
  --standalone \
  --nnodes=1 \
  --nproc_per_node="$NPROC" \
  -m bio_ilora.train_step7 \
  --mode train-real \
  --data-paths "$TRAIN_PATHS" \
  --output-dir "$RESULT_DIR" \
  --drug-embedding-npz "$DRUG_EMBEDDING_NPZ" \
  --target-embedding-npz "$TARGET_EMBEDDING_NPZ" \
  --batch-size "${BATCH_SIZE:-16}" \
  --num-workers "${NUM_WORKERS:-2}" \
  --max-steps "${MAX_STEPS:-80000}" \
  --log-every "${LOG_EVERY:-100}" \
  --save-every "${SAVE_EVERY:-5000}" \
  --repeat-data \
  --d-model "${D_MODEL:-256}" \
  --layers "${LAYERS:-4}" \
  --heads "${HEADS:-8}" \
  --dropout "${DROPOUT:-0.1}" \
  --lr "${LR:-8e-5}" \
  --weight-decay "${WEIGHT_DECAY:-1e-4}" \
  --lambda-dti "${LAMBDA_DTI:-0.6}" \
  --lambda-dta "${LAMBDA_DTA:-0.4}"

"$PYTHON" -m bio_ilora.evaluate_step7 \
  --checkpoint "$RESULT_DIR/latest_model.pt" \
  --data-paths "$SPLIT_DIR/unified_valid.jsonl.gz" \
  --output "$RESULT_DIR/eval_unified_valid.json" \
  --drug-embedding-npz "$DRUG_EMBEDDING_NPZ" \
  --target-embedding-npz "$TARGET_EMBEDDING_NPZ" \
  --device cuda:0 \
  --batch-size "${EVAL_BATCH_SIZE:-64}" \
  --num-workers 2 \
  --max-samples 300000

"$PYTHON" -m bio_ilora.evaluate_step7 \
  --checkpoint "$RESULT_DIR/latest_model.pt" \
  --data-paths "$EXTERNAL_DIR/yamanishi_08_warm_test.jsonl.gz" \
  --output "$RESULT_DIR/eval_yamanishi_warm_test.json" \
  --drug-embedding-npz "$DRUG_EMBEDDING_NPZ" \
  --target-embedding-npz "$TARGET_EMBEDDING_NPZ" \
  --device cuda:0 \
  --batch-size "${EVAL_BATCH_SIZE:-64}" \
  --num-workers 2 \
  --max-samples 0

"$PYTHON" -m bio_ilora.evaluate_step7 \
  --checkpoint "$RESULT_DIR/latest_model.pt" \
  --data-paths "$EXTERNAL_DIR/csar_nrc_hiq_dta_test.jsonl.gz" \
  --output "$RESULT_DIR/eval_csar_dta_test.json" \
  --drug-embedding-npz "$DRUG_EMBEDDING_NPZ" \
  --target-embedding-npz "$TARGET_EMBEDDING_NPZ" \
  --device cuda:0 \
  --batch-size "${CSAR_EVAL_BATCH_SIZE:-64}" \
  --num-workers 0 \
  --max-samples 0

"$PYTHON" data_process/07_split_builders/write_step7_report.py --result-dir "$RESULT_DIR"
