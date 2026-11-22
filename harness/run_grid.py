"""Generate: every model x quant level x item x temperature x sample, one JSON line per generation.

Output: results/<run>/generations.jsonl. Resumable: a key already on disk is never generated again,
so a crashed job continues where it stopped (run the same command again).

Key = "<model>|<quant>|<item id>|<temperature>|<sample>".

GPU use: llama-server is built with CUDA and every layer is offloaded ("gpu_layers": 99). "parallel": N
opens N slots; the server decodes all active slots in ONE batched forward pass per token (continuous
batching), so N requests in flight is a batch size of N on the GPU. The progress line prints GPU
utilisation; if it sits well below 90%, raise "parallel".

Design choices that matter for the statistics (explained in README "Why the grid looks like this"):
- temperature 0 is run `t0_repeats` times (default 2). With several slots the server batches requests
  together, and batching can change floating-point sums, so even greedy decoding can differ between
  two runs. Two repeats measure that noise floor; any quantization effect must be larger than it.
- temperature > 0 is run `samples` times with seeds seed+0, seed+1, ...; the same seeds are used for
  every quant level, so samples are paired across quant levels.
- a tool call the server cannot parse is the model's failure: it is stored with error "malformed" and
  never retried (see ModelOutputError in llama.py). Only server/network failures are retried.
- at temperature 0 the top alternatives of the first tokens are stored, to measure how close each item
  was to "call the tool" versus "answer in text" (the decision margin).
"""

from __future__ import annotations

import json
import shutil
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from . import bfcl
from .fetch_models import MODELS, built_path, obtain, remove
from .llama import LlamaServer, ModelOutputError
from .score import score


def items_for(cfg: dict) -> list[dict]:
    out = []
    for cat, n in cfg["items"].items():
        out += bfcl.load(cat, limit=n)
    return out


def plan_for(cfg: dict) -> list[tuple[float, int]]:
    """(temperature, sample index) pairs run for every item."""
    plan = []
    for t in cfg["temperatures"]:
        n = cfg.get("t0_repeats", 2) if t == 0 else cfg["samples"]
        plan += [(t, s) for s in range(n)]
    return plan


def count(cfg: dict) -> int:
    n_items = sum(len(bfcl.load(c, limit=n)) for c, n in cfg["items"].items())
    n_quant = sum(len(m["quants"]) for m in cfg["models"])
    return n_quant * n_items * len(plan_for(cfg))


def done_keys(path: Path) -> set[str]:
    done = set()
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                row = json.loads(line)
                if row.get("error") != "request_failed":  # failed requests are retried on the next run
                    done.add(row["key"])
            except (json.JSONDecodeError, KeyError):
                pass
    return done


def run_one(srv: LlamaServer, cfg: dict, model: str, quant: str, it: dict, t: float, s: int) -> dict:
    key = f"{model}|{quant}|{it['id']}|{t}|{s}"
    try:
        r = srv.chat(it["messages"], tools=it["tools"], temperature=t, seed=cfg.get("seed", 0) + s,
                     max_tokens=cfg.get("max_tokens", 256), top_logprobs=cfg.get("top_logprobs", 5) if t == 0 else 0)
        verdict = score(it, r["tool_calls"])
    except ModelOutputError as e:  # the model wrote a call the parser rejects: a model failure, final
        try:  # keep the rejected text for diagnosis (see LlamaServer.raw_text); never affects the score
            raw = srv.raw_text(it["messages"], tools=it["tools"], temperature=t, seed=cfg.get("seed", 0) + s,
                               max_tokens=cfg.get("max_tokens", 256))
        except Exception as e2:
            raw = f"<raw_text failed: {e2!r}>"
        r = {"content": "", "tool_calls": [], "parse_error": str(e), "raw_text": raw}
        verdict = {"correct": False, "error": "malformed"}
    except Exception as e:  # server/network trouble: recorded, never silently dropped; retried on the next run
        r = {"content": "", "tool_calls": [], "request_error": repr(e)}
        verdict = {"correct": False, "error": "request_failed"}
    return {"key": key, "model": model, "quant": quant, "item": it["id"], "category": it["category"],
            "temperature": t, "sample": s, **verdict, **r}


def gpu_line() -> str:
    """'util 97%, 21034 MiB' from nvidia-smi, or '' on a machine without one."""
    if not shutil.which("nvidia-smi"):
        return ""
    r = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used", "--format=csv,noheader,nounits"],
                       capture_output=True, text=True)
    try:
        util, mem = r.stdout.strip().splitlines()[0].split(", ")
        return f"  GPU {util}% {mem} MiB"
    except (IndexError, ValueError):
        return ""


def jobs_for(cfg: dict, items: list[dict], plan: list[tuple[float, int]], done: set[str]) -> list[tuple[dict, str, list]]:
    """(model, quant, work still to do) in run order, skipping levels that are already finished."""
    jobs = []
    for m in cfg["models"]:
        for quant in m["quants"]:
            todo = [(it, t, s) for it in items for t, s in plan
                    if f"{m['name']}|{quant}|{it['id']}|{t}|{s}" not in done]
            if todo:
                jobs.append((m, quant, todo))
    return jobs


def generate(cfg: dict, out: Path, limit_items: int | None = None, gen_name: str = "generations.jsonl",
             keep_models: bool | None = None) -> Path:
    """Run every (model, quant level) job; one llama-server per job, `parallel` requests in flight.

    Model files: each run keeps its files in models/<run name>/, so two runs can share a machine
    (Run C runs its control next to the main run). While the GPU works on one quant level, a background
    thread already downloads or builds the NEXT one, so the GPU never waits for a download or for
    llama-quantize. With "delete_after_use" each file is deleted once its generations are on disk; for a
    built model the fp16 file is kept until that model's last level is done, since every level is made
    from it."""
    delete = cfg.get("delete_after_use", False) if keep_models is None else not keep_models
    dest = MODELS / cfg["name"]
    gen_path = out / gen_name
    items = items_for(cfg)
    if limit_items:
        items = items[:limit_items]
    plan = plan_for(cfg)
    jobs = jobs_for(cfg, items, plan, done_keys(gen_path))
    parallel = cfg.get("parallel", 1)
    lock = threading.Lock()
    t_start = time.time()
    with gen_path.open("a", encoding="utf-8") as f, ThreadPoolExecutor(max_workers=1) as prep:
        nxt = prep.submit(obtain, jobs[0][0], jobs[0][1], dest) if jobs else None
        for j, (m, quant, todo) in enumerate(jobs):
            path = nxt.result()  # usually ready already: it was prepared while the previous level ran
            nxt = prep.submit(obtain, jobs[j + 1][0], jobs[j + 1][1], dest) if j + 1 < len(jobs) else None
            print(f"[generate] {m['name']} {quant}: {len(todo)} to do, {parallel} parallel", flush=True)
            t0 = time.time()
            with LlamaServer(path, port=cfg.get("port", 8089), ctx=cfg.get("ctx", 4096), parallel=parallel,
                             threads=cfg.get("threads"), gpu_layers=cfg.get("gpu_layers", 0),
                             binary=cfg.get("llama_server"), extra_args=cfg.get("server_args"),
                             log=out / f"server-{m['name']}-{quant}.log") as srv:
                with ThreadPoolExecutor(max_workers=parallel) as pool:
                    futs = [pool.submit(run_one, srv, cfg, m["name"], quant, it, t, s) for it, t, s in todo]
                    for i, fut in enumerate(as_completed(futs), 1):
                        row = fut.result()
                        with lock:
                            f.write(json.dumps(row, ensure_ascii=False) + "\n")
                            f.flush()
                        if i % 200 == 0 or i == len(todo):
                            rate = i / (time.time() - t0)
                            print(f"  {m['name']} {quant}: {i}/{len(todo)}  {rate:.1f} gen/s  "
                                  f"total {(time.time() - t_start) / 60:.1f} min{gpu_line()}", flush=True)
            if not delete:
                continue
            if not ("source" in m and quant == "fp16"):
                remove(path)
                print(f"[generate] deleted {path.name} to free disk", flush=True)
            last_of_model = j + 1 == len(jobs) or jobs[j + 1][0]["name"] != m["name"]
            if "source" in m and last_of_model:
                ref = built_path(m, "fp16", dest)
                if ref.exists():
                    ref.unlink()
                    print(f"[generate] deleted {ref.name} (all levels of {m['name']} done)", flush=True)
    return gen_path
