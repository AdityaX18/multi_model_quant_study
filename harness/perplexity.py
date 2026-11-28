"""Perplexity and KL divergence for every quant level, with llama.cpp's own `llama-perplexity` tool.

Why: quantization papers usually report perplexity on plain text. This study reports tool-call accuracy.
Measuring both on the same GGUF files shows whether perplexity would have warned about the tool-calling
damage (Llama-3.2-3B at q3_k_m, everything at q2_k) or would have called those files fine.

What is measured, per model (the same six models and seven levels as Runs A to C):
  fp16   perplexity on the text, and its token probabilities saved to a file (--kl-divergence-base)
  fp16   compared with its own saved file: KL divergence must be ~0 (a check that the setup works)
  others compared token by token with fp16 on the same text (--kl-divergence): their own perplexity,
         mean / median / 99th-percentile KL divergence from fp16, and how often the most likely next
         token is the same as fp16's ("same top token"). KL divergence is the number llama.cpp itself
         uses to compare quant levels; it is more sensitive than perplexity.
Text: WikiText-2 raw test set (downloaded once, CC BY-SA, not committed), the first `ppl_chunks` chunks
of `ppl_ctx` tokens; llama-perplexity scores the second half of each chunk.

Output: results/<name>/perplexity.jsonl (one row per model x quant) and the tool's full output per level
(ppl-<model>-<quant>.log), so any number can be re-read later without a GPU. Resumable: a (model, quant)
already in perplexity.jsonl is skipped.

Disk: the saved fp16 probabilities are large (scored tokens x vocabulary x 2 bytes: about 6-8 GB at the
default 100 chunks of 512 tokens) and are deleted when the model's last level is done.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .fetch_models import MODELS, built_path, obtain, remove

ROOT = Path(__file__).resolve().parents[1]
WIKITEXT = ROOT / "data" / "wikitext-2-raw" / "wiki.test.raw"

_NUM = r"([-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)"
_PM = r"\s*(?:±|\+/-)\s*"
# label in the tool's output -> (field, has an uncertainty)
_FIELDS = [
    (r"Mean PPL\(Q\)\s*:", "ppl", True),
    (r"Mean PPL\(base\)\s*:", "ppl_base", True),
    (r"Mean ln\(PPL\(Q\)/PPL\(base\)\)\s*:", "ln_ppl_ratio", True),
    (r"Mean PPL\(Q\)/PPL\(base\)\s*:", "ppl_ratio", True),
    (r"Mean\s+KLD:", "kld_mean", True),
    (r"Maximum\s+KLD:", "kld_max", False),
    (r"99\.9%\s+KLD:", "kld_p999", False),
    (r"99\.0%\s+KLD:", "kld_p99", False),
    (r"Median\s+KLD:", "kld_median", False),
    (r"Same top p:", "same_top_pct", True),
]


def parse_output(text: str) -> dict:
    """Numbers from llama-perplexity's output. Pure, so it is unit-tested.

    Plain mode ends with `Final estimate: PPL = 8.1234 +/- 0.05678`; KL-divergence mode prints blocks of
    `Label : value ± error` lines. Missing fields are simply absent from the result."""
    out = {}
    m = re.search(r"Final estimate: PPL = " + _NUM + _PM + _NUM, text)
    if m:
        out["ppl"], out["ppl_err"] = float(m.group(1)), float(m.group(2))
    for label, field, has_err in _FIELDS:
        pat = label + r"\s*" + _NUM + (r"\s*%?" + _PM + _NUM if has_err else "")
        m = re.search(pat, text)
        if m:
            out[field] = float(m.group(1))
            if has_err:
                out[field + "_err"] = float(m.group(2))
    return out


def perplexity_binary(cfg: dict | None = None) -> str | None:
    """llama-perplexity: config, $LLAMA_PERPLEXITY, next to $LLAMA_SERVER (same build), else on PATH."""
    if cfg and cfg.get("llama_perplexity"):
        return cfg["llama_perplexity"]
    if os.environ.get("LLAMA_PERPLEXITY"):
        return os.environ["LLAMA_PERPLEXITY"]
    server = os.environ.get("LLAMA_SERVER")
    if server and Path(server).with_name("llama-perplexity").exists():
        return str(Path(server).with_name("llama-perplexity"))
    return shutil.which("llama-perplexity")


def ppl_cmd(binary: str, model: Path, text: Path, base: Path, mode: str, ctx: int, chunks: int,
            gpu_layers: int, threads: int | None = None) -> list[str]:
    """The command line for one measurement. Pure, so it is unit-tested.
    mode "base": perplexity of the reference, saving its token probabilities to `base`;
    mode "kld": compare `model` with the saved reference (the tokens come from `base`, not from `text`)."""
    cmd = [binary, "-m", str(model), "-c", str(ctx), "--chunks", str(chunks), "-ngl", str(gpu_layers),
           "--kl-divergence-base", str(base)]
    cmd += ["-f", str(text)] if mode == "base" else ["--kl-divergence"]
    return cmd + (["-t", str(threads)] if threads else [])


def get_wikitext() -> Path:
    """WikiText-2 raw test set, the file llama.cpp's own scripts/get-wikitext-2.sh fetches."""
    if WIKITEXT.exists():
        return WIKITEXT
    from huggingface_hub import hf_hub_download

    z = hf_hub_download("ggml-org/ci", "wikitext-2-raw-v1.zip", repo_type="dataset",
                        local_dir=ROOT / ".cache" / "wikitext")
    zipfile.ZipFile(z).extractall(WIKITEXT.parents[1])
    if not WIKITEXT.exists():
        raise SystemExit(f"[perplexity] {WIKITEXT} not found after unzipping {z}")
    return WIKITEXT


def done_pairs(path: Path) -> set[tuple[str, str]]:
    if not path.exists():
        return set()
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    return {(r["model"], r["quant"]) for r in rows if r.get("ok")}


def _run(cmd: list[str], log: Path) -> tuple[str, float]:
    t0 = time.time()
    p = subprocess.run(cmd, capture_output=True, text=True)
    text = p.stdout + "\n" + p.stderr
    log.write_text(" ".join(cmd) + "\n\n" + text)
    if p.returncode != 0:
        raise RuntimeError(f"llama-perplexity exited {p.returncode}; see {log}")
    return text, time.time() - t0


def run(cfg: dict, out: Path) -> Path:
    """Every (model, quant) not yet in perplexity.jsonl. fp16 first for each model, since it is the base."""
    binary = perplexity_binary(cfg)
    if not binary:
        raise SystemExit("llama-perplexity not found: re-run scripts/setup_gpu.sh, or set LLAMA_PERPLEXITY")
    text = get_wikitext()
    ctx, chunks = cfg.get("ppl_ctx", 512), cfg.get("ppl_chunks", 100)
    ngl, threads = cfg.get("gpu_layers", 0), cfg.get("threads")
    ref = cfg.get("reference_quant", "fp16")
    dest = MODELS / cfg["name"]
    rows_path = out / "perplexity.jsonl"
    done = done_pairs(rows_path)
    delete = cfg.get("delete_after_use", False)

    for m in cfg["models"]:
        quants = [ref] + [q for q in m["quants"] if q != ref]
        todo = [q for q in quants if (m["name"], q) not in done]
        if not todo:
            print(f"[perplexity] {m['name']}: all levels done", flush=True)
            continue
        base = dest / f"{m['name']}-{ref}.kld"
        need_ref_row = ref in todo
        if not base.exists():  # every other level is compared with this file, so (re)make it first
            todo = [ref] + [q for q in todo if q != ref]
        # download ahead only within one model: keeps disk at one fp16 + two levels + the base file
        with ThreadPoolExecutor(max_workers=1) as prep:
            nxt = prep.submit(obtain, m, todo[0], dest)
            for j, q in enumerate(todo):
                path = nxt.result()
                nxt = prep.submit(obtain, m, todo[j + 1], dest) if j + 1 < len(todo) else None
                log = out / f"ppl-{m['name']}-{q}.log"
                if q == ref:
                    base.parent.mkdir(parents=True, exist_ok=True)
                    tmp = base.with_suffix(".part")
                    t, secs = _run(ppl_cmd(binary, path, text, tmp, "base", ctx, chunks, ngl, threads), log)
                    tmp.rename(base)
                    row = parse_output(t)
                    # sanity check: the reference against its own saved probabilities, KLD should be ~0
                    t2, secs2 = _run(ppl_cmd(binary, path, text, base, "kld", ctx, chunks, ngl, threads),
                                     out / f"ppl-{m['name']}-{q}-self.log")
                    self_check = parse_output(t2)
                    row.update({"self_kld_mean": self_check.get("kld_mean"),
                                "self_same_top_pct": self_check.get("same_top_pct")})
                    secs += secs2
                else:
                    t, secs = _run(ppl_cmd(binary, path, text, base, "kld", ctx, chunks, ngl, threads), log)
                    row = parse_output(t)
                if q == ref and not need_ref_row:  # base file re-made after a restart; its row already exists
                    print(f"[perplexity] {m['name']} {q}: base probabilities re-made ({secs:.0f} s)", flush=True)
                else:
                    ok = row.get("ppl") is not None and (q == ref or row.get("kld_mean") is not None)
                    row = {"model": m["name"], "quant": q, "ctx": ctx, "chunks": chunks, **row,
                           "seconds": round(secs, 1), "ok": ok, "log": log.name}
                    with rows_path.open("a", encoding="utf-8") as f:
                        f.write(json.dumps(row) + "\n")
                    shown = (f"PPL {row.get('ppl')}" + (f", KLD {row.get('kld_mean')}, same top token "
                             f"{row.get('same_top_pct')}%" if q != ref else f", self-KLD {row.get('self_kld_mean')}"))
                    print(f"[perplexity] {m['name']} {q}: {shown} ({secs:.0f} s)"
                          + ("" if ok else f"  WARNING: could not read the numbers, see {log.name}"), flush=True)
                if delete and not ("source" in m and q == ref):
                    remove(path)
            if delete:
                if "source" in m and built_path(m, ref, dest).exists():
                    built_path(m, ref, dest).unlink()
                if base.exists():
                    base.unlink()
                print(f"[perplexity] {m['name']}: done, model files and base probabilities deleted", flush=True)
    return rows_path


def table(rows_path: Path) -> str:
    """A plain text table of the results, printed at the end and saved next to them."""
    rows = [json.loads(line) for line in rows_path.read_text().splitlines() if line.strip()]
    fmt = "{:<14} {:<7} {:>9} {:>10} {:>11} {:>10}"
    lines = [fmt.format("model", "quant", "PPL", "PPL ratio", "mean KLD", "same top")]
    for r in rows:
        ratio = f"{r['ppl_ratio']:.4f}" if r.get("ppl_ratio") is not None else "1"
        kld = f"{r['kld_mean']:.4f}" if r.get("kld_mean") is not None else f"self {r.get('self_kld_mean')}"
        same = f"{r['same_top_pct']:.2f}%" if r.get("same_top_pct") is not None else "-"
        lines.append(fmt.format(r["model"], r["quant"], f"{r.get('ppl', float('nan')):.4f}", ratio, kld, same))
    return "\n".join(lines)
