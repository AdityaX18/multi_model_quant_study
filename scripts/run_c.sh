#!/usr/bin/env bash
# Run C, the last GPU run: a second model family (Llama 3.2 1B, 3.2 3B, 3.1 8B) on the same grid as
# Runs A and B, plus a small control run. Safe to re-run after a crash: finished work is skipped.
#   nohup bash scripts/run_c.sh > run_c.log 2>&1 &
#
# Both parts run AT THE SAME TIME on the one GPU (separate servers, ports 8089 and 8090, separate model
# folders), which saves the control's hour:
#   main    (~9 h): 3 Llama models x 7 levels x 840 items x 4 temperatures, 299,880 generations,
#                   32 requests in flight like Runs A/B.                          log: run_c.log
#   control (~1 h): Qwen2.5-1.5B and Llama-3.2-1B, fp16 and q4_k_m, temperature 0 twice, ONE request
#                   at a time. Measures how much of the T=0 disagreement comes from batching.
#                                                                                 log: run_c_control.log
# GPU memory with both: about 37 GB of 48 at the peak (8B fp16 + cache, plus a 1.5B model).
set -uo pipefail
cd "$(dirname "$0")/.."
# fail now, not at 3 am: the 8B step needs ~40 GB of free disk for a short time
FREE_GB=$(( $(df -Pk . | awk 'NR==2 {print $4}') / 1024 / 1024 ))
if [ "$FREE_GB" -lt 45 ]; then
  echo "[run_c] STOP: only ${FREE_GB} GB free here, Run C needs about 45 GB. Free some space and re-run."
  exit 1
fi
echo "[run_c] disk: ${FREE_GB} GB free, OK"
bash scripts/run_full.sh configs/l40_run_c_control.json > run_c_control.log 2>&1 &
CONTROL=$!
echo "[run_c] control started in the background (log: run_c_control.log)"
bash scripts/run_full.sh configs/l40_run_c.json
MAIN=$?
wait $CONTROL && echo "[run_c] control finished" || echo "[run_c] control FAILED: see run_c_control.log"
echo "[run_c] send back: results/l40-run-c.tar.gz and results/l40-run-c-control.tar.gz"
exit $MAIN
