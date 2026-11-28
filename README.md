# Does quantization × temperature break small tool-callers?

Sprint 1 (Nov 2026). Applies Conscious Engines' factorial design (arXiv 2606.29581: quantization ×
sampling temperature, on safety refusals) to **tool calling**: two model families (Qwen2.5 1.5B / 3B / 7B
and Llama 3.2 1B / 3.2 3B / 3.1 8B), seven GGUF quantization levels, 840 BFCL items, four temperatures
with repeated samples.

## One command
```bash
python -m harness.pipeline --config configs/smoke.json      # laptop, ~6 min, 208 generations
python -m harness.pipeline --config configs/l40_run_a.json   # big GPU: 1.5B + 3B, 199,920 generations
python -m harness.pipeline --config configs/l40_run_b.json   # big GPU: 7B, 99,960 generations (RUN_ON_GPU.md)
bash scripts/run_c.sh                                        # big GPU: Llama family + batching control
```
Stages: check → preflight → generate → score → analyse → pack. Re-running skips finished work.

## Folder map
| Path | What it does | Author |
|---|---|---|
| `configs/*.json` | The experiment: which models, quant levels, items, temperatures, samples | you decide |
| `data/bfcl/` | 840 BFCL v4 items and answer keys (Apache-2.0, from ShishirPatil/gorilla) | copied |
| `harness/bfcl.py` | Load items, convert BFCL schemas to OpenAI tool format | AI, you read |
| `harness/score.py` | Grade one output: correct, or which error | AI, **you read line by line** |
| `harness/llama.py` | Start/stop `llama-server` for one GGUF file, send chat requests | AI, you read |
| `harness/fetch_models.py` | Download GGUF files (Qwen), or build every level from one full-precision file with llama-quantize (Llama) | AI, you read |
| `harness/run_grid.py` | The loop: model × quant × item × temperature × sample, parallel, resumable; prepares the next level while the GPU works | AI, you read |
| `harness/pipeline.py` | The one command that runs every stage | AI, you read |
| `harness/perplexity.py` | Perplexity and KL divergence vs fp16 on WikiText-2 (llama-perplexity), per level | AI, you read |
| `harness/sustained.py` | Speed under sustained load (TinyBench protocol), separate from accuracy | AI |
| `core/stats.py` | Wilson, McNemar, Holm, paired bootstrap, flip rate, CDI | **you** |
| `core/analysis.py` | scored.jsonl → tables and plots | **you** |
| `tests/test_harness.py` | Tests for the plumbing (12) | AI |
| `tests/test_stats.py`, `tests/test_analysis.py` | Tests for your code, written before the code | **you** |
| `notes/` | prereg, paper notes, decision record, nightly log | you |
| `scripts/`, `Dockerfile`, `RUN_ON_GPU.md` | GPU setup and the overnight run | AI |

## Data flow
```
config ──► one GGUF at a time into models/ (deleted after use when "delete_after_use" is set)
                         │
items (bfcl.py) ──► generate (run_grid.py + llama.py) ──► results/<run>/generations.jsonl   raw outputs
                                                              │
                                                score (score.py) ──► scored.jsonl         one row per generation
                                                              │
                                              analyse (core/analysis.py + core/stats.py) ──► report/
```
Raw outputs are kept, so a scorer fix only needs `--stages score analyse`, never a new GPU run.

## Why the grid looks like this
- **fp16 is the reference**, not q8_0: every quant level is compared with the unquantized model.
- **Temperature 0 runs twice.** Batched GPU inference can change float sums, so even greedy decoding
  can flip between two identical runs. The two repeats measure that noise floor; a quantization effect
  only counts if it is larger.
- **Same seeds across quant levels**, so samples are paired and paired tests apply.
- **First-token alternatives at T=0** are stored: how close each item was to "call" versus "answer in
  text". That margin is the mechanism behind the temperature interaction.
- **Same quantization recipe for both families.** Qwen's official GGUFs are plain llama-quantize output
  (no imatrix keys in their headers). Ready-made Llama GGUFs are either missing levels or imatrix-calibrated,
  so Run C downloads one full-precision Llama file and makes every level itself, with no imatrix, at the
  same llama.cpp commit. Family is then the only difference.
- **A batching control.** The control run repeats T=0 with ONE request at a time. If those repeats agree
  and the batched ones (Runs A/B/C, 32 at a time) do not, the T=0 noise floor is caused by batching.
- **An output the server cannot parse is a malformed call**, scored wrong (on irrelevance items too:
  the model did try to call) and never retried, because retrying a sample keeps only the lucky ones.
  The rejected text is re-generated from the same prompt and seed and stored as `raw_text`, and the
  scorer labels why it failed (`unparsed_kind`: wrapper / invalid_json / other). Found in the Llama
  smoke test: Llama-3.2-1B often writes its call in the tool-LIST shape
  `{"type": "function", "function": {...}}` instead of the `{"name": ..., "parameters": ...}` shape its
  own template asks for.
- **Budget:** generations = Σ quant levels × items × (t0_repeats + (temperatures − 1) × samples).
