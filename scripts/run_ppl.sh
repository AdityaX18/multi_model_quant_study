#!/usr/bin/env bash
# Perplexity + KL divergence vs fp16 for all six models (Qwen2.5 1.5B/3B/7B, Llama 3.2 1B/3B, 3.1 8B),
# seven levels each, on WikiText-2. Safe to re-run after a crash: finished levels are skipped.
#   nohup bash scripts/run_ppl.sh > run_ppl.log 2>&1 &
# Most of the time is downloading/building the same GGUF files as Runs A-C; each measurement is short.
set -euo pipefail
cd "$(dirname "$0")/.."
# peak: an 8B fp16 file (16 GB) + two levels being used/prepared (up to 17 GB) + saved fp16 probabilities (~7 GB)
FREE_GB=$(( $(df -Pk . | awk 'NR==2 {print $4}') / 1024 / 1024 ))
if [ "$FREE_GB" -lt 50 ]; then
  echo "[run_ppl] STOP: only ${FREE_GB} GB free here, this needs about 50 GB. Free some space and re-run."
  exit 1
fi
echo "[run_ppl] disk: ${FREE_GB} GB free, OK"
export LLAMA_SERVER="${LLAMA_SERVER:-$PWD/.cache/llama.cpp/build/bin/llama-server}"
export LLAMA_PERPLEXITY="${LLAMA_PERPLEXITY:-$PWD/.cache/llama.cpp/build/bin/llama-perplexity}"
. .venv/bin/activate
python -m harness.pipeline --config configs/l40_ppl.json --stages perplexity pack
echo "[run_ppl] send back: results/l40-ppl.tar.gz"
