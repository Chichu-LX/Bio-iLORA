#!/usr/bin/env bash
set -euo pipefail

ROOT="${ROOT:-/root/dti-dta}"
PY="${PY:-/root/anaconda3/envs/dti_dta/bin/python}"
GPU="${GPU:-3}"

cd "$ROOT"
source scripts/project_env.sh
mkdir -p logs results/llm_bio_lora_control experiments/11_llm_bio_lora_control/tables experiments/11_llm_bio_lora_control/outputs

export CUDA_VISIBLE_DEVICES="$GPU"
export TOKENIZERS_PARALLELISM=false
export TRANSFORMERS_NO_ADVISORY_WARNINGS=1

COMMON_ARGS=(
  --train-path data/05_splits/step7/unified_train.jsonl.gz
  --valid-path data/05_splits/step7/unified_valid.jsonl.gz
  --max-train-examples "${MAX_TRAIN_EXAMPLES:-40000}"
  --max-valid-examples "${MAX_VALID_EXAMPLES:-20000}"
  --max-length "${MAX_LENGTH:-192}"
  --batch-size "${BATCH_SIZE:-1}"
  --grad-accum "${GRAD_ACCUM:-16}"
  --max-steps "${MAX_STEPS:-1200}"
  --eval-every "${EVAL_EVERY:-200}"
  --rank "${LORA_RANK:-8}"
  --alpha "${LORA_ALPHA:-16}"
  --num-experts "${LORA_EXPERTS:-4}"
  --last-n-layers "${LAST_N_LAYERS:-4}"
  --target-modules "${TARGET_MODULES:-q_proj,v_proj}"
  --device-map "${DEVICE_MAP:-none}"
  --balance-dti
  --save-predictions
)

run_one() {
  local label="$1"
  local model_path="$2"
  local trust="$3"
  local mode="$4"
  local out_dir="results/llm_bio_lora_control/${label}_${mode}"
  local log_file="logs/llm_bio_lora_${label}_${mode}.log"
  echo "[run] label=${label} mode=${mode} model=${model_path} out=${out_dir}"
  local extra=()
  if [[ "$trust" == "1" ]]; then
    extra+=(--trust-remote-code)
  fi
  "$PY" -m llm_bio_lora.train_eval \
    --model-name-or-path "$model_path" \
    --model-label "$label" \
    --mode "$mode" \
    --output-dir "$out_dir" \
    "${COMMON_ARGS[@]}" \
    "${extra[@]}" 2>&1 | tee "$log_file"
}

# Prefer local server paths if the user has already downloaded models there.
QWEN_MODEL="${QWEN_MODEL:-Qwen/Qwen2.5-7B-Instruct}"
QWEN_LABEL="${QWEN_LABEL:-qwen2_5_7b}"
LLAMA_MODEL="${LLAMA_MODEL:-openlm-research/open_llama_7b_v2}"
LLAMA_LABEL="${LLAMA_LABEL:-llama_7b}"

if [[ "${SKIP_QWEN:-0}" != "1" ]]; then
  for mode in unfinetuned_lora bio_lora; do
    run_one "$QWEN_LABEL" "$QWEN_MODEL" "${QWEN_TRUST_REMOTE_CODE:-0}" "$mode"
  done
fi

if [[ "${SKIP_LLAMA:-0}" != "1" ]]; then
  for mode in unfinetuned_lora bio_lora; do
    run_one "$LLAMA_LABEL" "$LLAMA_MODEL" "${LLAMA_TRUST_REMOTE_CODE:-0}" "$mode"
  done
fi

"$PY" -m llm_bio_lora.aggregate_results
