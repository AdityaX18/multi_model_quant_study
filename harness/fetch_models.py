"""Get the GGUF file for one quant level: download it, or make it from a full-precision file.

Two ways, chosen per model in the config:

1. Download (Qwen). The model has "repo" and "stem"; the publisher's own files are used as they are.
     python -m harness.fetch_models --repo Qwen/Qwen2.5-1.5B-Instruct-GGUF --stem qwen2.5-1.5b-instruct \\
         --quants fp16 q8_0 q4_k_m
   Larger models are stored in parts ("...-q8_0-00001-of-00003.gguf"). llama-server loads a split model
   when given the FIRST part, so `fetch` downloads every part and returns the path of the first one.

2. Build (Llama, Run C). The model has a "source": ONE full-precision GGUF. It is turned into an fp16
   file, and every other level is made from that fp16 file with llama.cpp's `llama-quantize`, with no
   calibration data (no "imatrix"). Why: Qwen's official files were made exactly this way (their headers
   carry no imatrix keys), while ready-made Llama files on Hugging Face are either missing levels or were
   calibrated with an imatrix. Building them ourselves gives both families the same recipe, made by the
   same llama.cpp commit, so "family" is the only thing that differs.
"""

from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "models"

# config name -> llama-quantize type name
QUANT_TYPES = {"fp16": "F16", "q8_0": "Q8_0", "q6_k": "Q6_K", "q5_k_m": "Q5_K_M",
               "q4_k_m": "Q4_K_M", "q3_k_m": "Q3_K_M", "q2_k": "Q2_K"}
# file size relative to fp16, measured on Llama-3.1-8B; only used for the preflight disk/time estimate
SIZE_RATIO = {"fp16": 1.0, "q8_0": 0.531, "q6_k": 0.411, "q5_k_m": 0.357, "q4_k_m": 0.306,
              "q3_k_m": 0.250, "q2_k": 0.198}
# bytes of the source file relative to its fp16 version
SOURCE_RATIO = {"f16": 1.0, "bf16": 1.0, "f32": 2.0}


def files_for(repo_files: list[str], stem: str, quant: str) -> list[str]:
    """The GGUF file(s) for one quant level, first part first. Pure function, so it is unit-tested."""
    single = f"{stem}-{quant}.gguf"
    if single in repo_files:
        return [single]
    part = re.compile(re.escape(f"{stem}-{quant}-") + r"(\d{5})-of-(\d{5})\.gguf$")
    parts = sorted(f for f in repo_files if part.match(f))
    if not parts:
        raise FileNotFoundError(f"no file for {stem} {quant}; available: {sorted(f for f in repo_files if f.endswith('.gguf'))}")
    return parts


def fetch(repo: str, stem: str, quant: str, dest: Path = MODELS) -> Path:
    from huggingface_hub import hf_hub_download, list_repo_files

    dest.mkdir(parents=True, exist_ok=True)
    names = files_for(list_repo_files(repo), stem, quant)
    paths = [Path(hf_hub_download(repo, n, local_dir=dest)) for n in names]
    return paths[0]


def sizes(repo: str, stem: str, quants: list[str]) -> dict[str, int]:
    """Bytes on disk for each quant level, read from the Hugging Face file listing (no download)."""
    from huggingface_hub import list_repo_tree

    tree = {f.path: f.size for f in list_repo_tree(repo) if f.path.endswith(".gguf")}
    return {q: sum(tree[n] for n in files_for(list(tree), stem, q)) for q in quants}


def remove(first_part: Path) -> None:
    """Delete one quant level's file(s), all parts of a split file included."""
    base = re.sub(r"(-\d{5}-of-\d{5})?\.gguf$", "", first_part.name)
    for f in first_part.parent.glob(base + "*.gguf"):
        f.unlink()


def quantize_binary() -> str | None:
    """llama-quantize: $LLAMA_QUANTIZE, else next to $LLAMA_SERVER (same build), else on PATH."""
    if os.environ.get("LLAMA_QUANTIZE"):
        return os.environ["LLAMA_QUANTIZE"]
    server = os.environ.get("LLAMA_SERVER")
    if server:
        sibling = Path(server).with_name("llama-quantize")
        if sibling.exists():
            return str(sibling)
    return shutil.which("llama-quantize")


def quantize_cmd(binary: str, src: Path, dst: Path, quant: str, threads: int | None = None) -> list[str]:
    """The llama-quantize command line: `llama-quantize SRC DST TYPE [THREADS]`. Pure, so it is tested.
    No --imatrix flag on purpose: plain rounding, the same recipe as Qwen's official files."""
    cmd = [binary, str(src), str(dst), QUANT_TYPES[quant]]
    return cmd + [str(threads)] if threads else cmd


def built_path(m: dict, quant: str, dest: Path = MODELS) -> Path:
    return dest / f"{m['stem']}-{quant}.gguf"


def _quantize(src: Path, dst: Path, quant: str) -> None:
    binary = quantize_binary()
    if not binary:
        raise SystemExit("llama-quantize not found: re-run scripts/setup_gpu.sh, or set LLAMA_QUANTIZE")
    tmp = dst.with_suffix(".part")  # written under a temporary name, so a crash never leaves a half file
    # half the cores: quantizing runs next to a live llama-server, which needs CPU for its own work
    subprocess.run(quantize_cmd(binary, src, tmp, quant, max(1, (os.cpu_count() or 2) // 2)), check=True,
                   stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT)
    tmp.rename(dst)
    print(f"[build] {dst.name}: {dst.stat().st_size / 1e9:.2f} GB", flush=True)


def build(m: dict, quant: str, dest: Path = MODELS) -> Path:
    """Make one quant level from the model's "source" file; reuse it if already on disk."""
    from huggingface_hub import hf_hub_download

    dest.mkdir(parents=True, exist_ok=True)
    ref = built_path(m, "fp16", dest)
    if not ref.exists():
        src_cfg = m["source"]
        src = Path(hf_hub_download(src_cfg["repo"], src_cfg["file"], local_dir=dest))
        if src_cfg.get("type", "f16") == "f16":
            src.rename(ref)
        else:  # bf16 or f32 -> f16 once; every level below is then made from the same fp16 file
            _quantize(src, ref, "fp16")
            src.unlink()
    if quant == "fp16":
        return ref
    out = built_path(m, quant, dest)
    if not out.exists():
        _quantize(ref, out, quant)
    return out


def obtain(m: dict, quant: str, dest: Path = MODELS) -> Path:
    """The one entry point the grid uses: build if the model has a "source", else download."""
    return build(m, quant, dest) if "source" in m else fetch(m["repo"], m["stem"], quant, dest)


def sizes_for(m: dict) -> dict[str, int]:
    """Bytes per quant level, without downloading: exact for downloads, estimated for built files."""
    if "source" not in m:
        return sizes(m["repo"], m["stem"], m["quants"])
    from huggingface_hub import list_repo_tree

    src = m["source"]
    raw = next(f.size for f in list_repo_tree(src["repo"]) if f.path == src["file"])
    f16 = raw / SOURCE_RATIO[src.get("type", "f16")]
    return {q: int(f16 * SIZE_RATIO[q]) for q in m["quants"]}


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo", required=True)
    ap.add_argument("--stem", required=True, help="file name before the quant suffix, e.g. qwen2.5-3b-instruct")
    ap.add_argument("--quants", nargs="+", required=True)
    a = ap.parse_args(argv)
    for q in a.quants:
        p = fetch(a.repo, a.stem, q)
        base = re.sub(r"(-\d{5}-of-\d{5})?\.gguf$", "", p.name)
        size = sum(f.stat().st_size for f in p.parent.glob(base + "*.gguf"))
        print(f"{q}: {p} ({size / 1e9:.2f} GB)")


if __name__ == "__main__":
    main()
