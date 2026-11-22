# Running the grid on a big GPU (for Deepesh)

## Run C, the last one (Llama family)
Runs A and B are done. Run C repeats the same grid on a second model family, plus a control run that
goes on at the same time. In the folder you already used for A and B:
```bash
git pull                                   # new code; your results/ folder is not touched
bash scripts/setup_gpu.sh                  # builds llama-quantize next to llama-server; 12 tests should pass
nohup bash scripts/run_c.sh > run_c.log 2>&1 &
tail -f run_c.log                          # main run; the control writes to run_c_control.log
```
| Part | Config | What | Generations | Time (L40S) |
|---|---|---|---|---|
| main | `configs/l40_run_c.json` | Llama 3.2 1B, 3.2 3B, 3.1 8B, 7 levels each, same grid and 32 parallel requests as A/B | 299,880 | ~9 h |
| control | `configs/l40_run_c_control.json` | Qwen2.5-1.5B + Llama-3.2-1B, fp16 and q4_k_m, T=0 twice, one request at a time, port 8090 | 6,720 | ~1 h, alongside the main run |

How it saves time: both parts share the GPU (two servers, two ports, two model folders under
`models/`), and while the GPU works on one quant level the next one is already being downloaded or
built in the background, so the GPU does not sit idle between levels.

New in this run: for each Llama size ONE full-precision file is downloaded (2.5, 6.4 and 16 GB) and the
other levels are made on your machine by llama-quantize (about a minute each, on half the CPU cores).
Peaks: disk about 40 GB for a short time (the 8B source is downloaded and converted while the 3B finishes),
otherwise under 25 GB (the script stops at once, with a message, if less than 45 GB is free); GPU memory about 37 GB of 48. No Hugging Face token needed: the repos are public.

Lines to expect in `run_c.log`: `[build] llama-3.2-1b-instruct-q8_0.gguf: 1.32 GB` (a level was made),
then the usual progress lines. Many `unparsed peg-native output` warnings in the Llama-1B server logs
are expected: that small model often writes its tool calls in the wrong shape, which is part of what
we measure. If `[preflight]` says STOP, send me `run_c.log`, `run_c_control.log` and
`results/l40-run-c/server-*.log`.

Send back: `results/l40-run-c.tar.gz` and `results/l40-run-c-control.tar.gz`.

## Runs A and B (done)
| Run | Config | Models | Generations | Download in total | Disk at any moment |
|---|---|---|---|---|---|
| A | `configs/l40_run_a.json` | Qwen2.5 1.5B and 3B, 7 quant levels each | 199,920 | 32 GB | under 7 GB |
| B | `configs/l40_run_b.json` | Qwen2.5 7B, 7 quant levels | 99,960 | 47 GB | under 16 GB |

Each GGUF file is downloaded right before it is used and deleted as soon as its outputs are saved
(`"delete_after_use": true`), so disk never holds more than one file. GPU memory: the largest model is
15 GB of weights plus about 4 GB of cache at 32 parallel requests, so about 20 GB of the 48.

## How the GPU is used
- llama.cpp is built with CUDA (`-DGGML_CUDA=ON`) and every layer is on the GPU (`"gpu_layers": 99`).
- Batching: `"parallel": 32` keeps 32 requests in flight. llama-server decodes all active requests in
  one batched forward pass per token (continuous batching), so this is a batch size of 32.
- The log prints generations per second and GPU utilisation every 200 generations. If utilisation sits
  below ~90%, raise `"parallel"` to 64 in the config and re-run the same command (it resumes).

## Needs
Linux, NVIDIA driver + CUDA toolkit (`nvcc --version` works), git, cmake, python3 with venv, internet.
No Hugging Face login or token: the Qwen and Llama GGUF repos used here are public.

## Steps
```bash
git clone https://github.com/AdityaX18/multi_model_quant_study.git && cd multi_model_quant_study
bash scripts/setup_gpu.sh                 # builds llama.cpp with CUDA, venv, 12 tests should pass
nohup bash scripts/run_full.sh configs/l40_run_a.json > run_a.log 2>&1 &
tail -f run_a.log
```
Later, for the 7B: `nohup bash scripts/run_full.sh configs/l40_run_b.json > run_b.log 2>&1 &`

After a few minutes the log prints two `[preflight]` lines: how many layers went to the GPU, and a time
estimate for the whole run. If it says STOP, or 0 layers were offloaded, send me the log and
`results/l40-run-a/server-*.log`.

## If you need the GPU back
Kill it any time. Re-running the same command resumes; nothing finished is redone. To pack what exists
so far: `python -m harness.pipeline --config configs/l40_run_a.json --stages score pack`

## What to send back
`results/l40-run-a.tar.gz` and later `results/l40-run-b.tar.gz` (the last log line prints the path).
