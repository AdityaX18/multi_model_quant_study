#!/usr/bin/env bash
# One-time setup on a Linux machine with an NVIDIA GPU (tested path: Ubuntu + CUDA toolkit installed).
# Builds llama.cpp with CUDA at the same commit used for the CPU smoke run (llama-server to run models,
# llama-quantize to make the Llama quant levels for Run C, llama-perplexity for the perplexity run), makes a Python venv, runs the plumbing tests.
# Takes ~10 minutes the first time, mostly the CUDA build. Safe to re-run: on a machine that already has
# llama-server it only builds llama-quantize (a minute or two).
set -euo pipefail
cd "$(dirname "$0")/.."
LLAMA_COMMIT=f3b407c
BIN=.cache/llama.cpp/build/bin
if [ ! -x $BIN/llama-server ] || [ ! -x $BIN/llama-quantize ] || [ ! -x $BIN/llama-perplexity ]; then
  mkdir -p .cache
  [ -d .cache/llama.cpp ] || git clone https://github.com/ggml-org/llama.cpp .cache/llama.cpp
  git -C .cache/llama.cpp checkout -q "$LLAMA_COMMIT"
  cmake -S .cache/llama.cpp -B .cache/llama.cpp/build -DGGML_CUDA=ON -DLLAMA_CURL=OFF -DCMAKE_BUILD_TYPE=Release
  cmake --build .cache/llama.cpp/build --target llama-server llama-quantize llama-perplexity -j "$(nproc)"
fi
python3 -m venv .venv
. .venv/bin/activate
pip install -q -r requirements.txt
python -m pytest tests/test_harness.py -q
echo
echo "Ready. Run:"
echo "  export LLAMA_SERVER=$PWD/.cache/llama.cpp/build/bin/llama-server"
echo "  nohup bash scripts/run_ppl.sh > run_ppl.log 2>&1 &"
