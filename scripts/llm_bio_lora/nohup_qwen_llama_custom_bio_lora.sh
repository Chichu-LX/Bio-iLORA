#!/usr/bin/env bash
set -euo pipefail

ROOT="${ROOT:-$(cd "$(dirname "$0")/../.." && pwd)}"
cd "$ROOT"
mkdir -p logs

LOG="logs/llm_bio_lora_qwen_llama.nohup.log"
nohup bash scripts/llm_bio_lora/run_qwen_llama_custom_bio_lora.sh > "$LOG" 2>&1 &
echo $! > logs/llm_bio_lora_qwen_llama.pid
echo "started pid=$(cat logs/llm_bio_lora_qwen_llama.pid) log=$LOG"

