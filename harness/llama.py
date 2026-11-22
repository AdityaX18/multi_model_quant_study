"""Start and stop a llama.cpp server for one GGUF file, and send it chat requests.

llama-server speaks the OpenAI chat-completions format, so the same client code works against vLLM or
Ollama later. `--jinja` turns on the model's own chat template, which is what makes tool calls work.

`parallel` > 1 opens that many slots: the server batches requests from several threads together,
which is how a big GPU stays busy. llama-server divides the context between slots, so the total
context passed with -c is ctx * parallel.
"""

from __future__ import annotations

import json
import os
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path


class ModelOutputError(Exception):
    """The server could not parse what the model wrote into a tool call (HTTP 500 from llama.cpp's
    tool-call parser). This is the MODEL's failure, a malformed call, not a server or network failure:
    it is scored as "malformed" and never retried. Retrying would be wrong: at temperature > 0 a retry
    draws a new sample, so only the models that happen to produce a parsable output the second time
    would survive, and the broken outputs would silently disappear from the data."""


def is_parser_rejection(status: int, message: str) -> bool:
    """llama.cpp answers 500 with e.g. "The model produced output that does not match the expected
    peg-native format" when its tool-call parser fails. Pure, so it is tested."""
    m = message.lower()
    return status == 500 and ("does not match the expected" in m or "failed to parse" in m)


class LlamaServer:
    def __init__(self, model: str | Path, port: int = 8089, ctx: int = 4096, threads: int | None = None,
                 gpu_layers: int = 0, parallel: int = 1, binary: str | None = None,
                 extra_args: list[str] | None = None, log: str | Path | None = None):
        self.model = Path(model)
        self.port = port
        self.url = f"http://127.0.0.1:{port}"
        self.binary = binary or os.environ.get("LLAMA_SERVER", "llama-server")
        self.args = [self.binary, "-m", str(self.model), "--port", str(port), "-c", str(ctx * parallel),
                     "--jinja", "-ngl", str(gpu_layers), "--no-webui", "-np", str(parallel)]
        if threads:
            self.args += ["-t", str(threads)]
        self.args += list(extra_args or [])
        self.log = Path(log) if log else None
        self.proc: subprocess.Popen | None = None

    def __enter__(self) -> "LlamaServer":
        out = open(self.log, "w") if self.log else subprocess.DEVNULL
        self.proc = subprocess.Popen(self.args, stdout=out, stderr=subprocess.STDOUT)
        deadline = time.time() + 600  # a 15 GB fp16 file can take minutes to load from a slow disk
        while time.time() < deadline:
            if self.proc.poll() is not None:
                raise RuntimeError(f"llama-server exited early (code {self.proc.returncode}); see {self.log}")
            try:
                with urllib.request.urlopen(self.url + "/health", timeout=2) as r:
                    if json.load(r).get("status") == "ok":
                        return self
            except (urllib.error.URLError, ConnectionError, TimeoutError, json.JSONDecodeError):
                time.sleep(0.5)
        raise TimeoutError("llama-server did not become healthy in 600 s")

    def __exit__(self, *exc) -> None:
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=20)
            except subprocess.TimeoutExpired:
                self.proc.kill()

    def _post(self, path: str, body: dict, timeout: int = 600) -> dict:
        req = urllib.request.Request(self.url + path, data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.load(r)

    def raw_text(self, messages: list[dict], tools: list[dict] | None = None, temperature: float = 0.0,
                 seed: int = 0, max_tokens: int = 256) -> str:
        """What the model writes for this request, as plain text, with no tool-call parsing.

        Used only after the parser rejected a reply, so the rejected text is kept for diagnosis. It is the
        same prompt (the server's own chat template, via /apply-template), the same temperature and seed,
        sent to /completion. It is a RE-generation, not the original reply: with batching the numbers can
        differ slightly, so at temperature > 0 it is occasionally a different sample. The score of the row
        does not depend on it; it only tells us WHY the call was malformed."""
        body = {"messages": messages}
        if tools:
            body["tools"] = tools
        prompt = self._post("/apply-template", body)["prompt"]
        out = self._post("/completion", {"prompt": prompt, "temperature": temperature, "seed": seed,
                                         "n_predict": max_tokens, "cache_prompt": False})
        return out.get("content", "")

    def chat(self, messages: list[dict], tools: list[dict] | None = None, temperature: float = 0.0,
             seed: int = 0, max_tokens: int = 256, top_logprobs: int = 0, timeout: int = 600) -> dict:
        """One completion. Returns the message, timing from the server's own counters and, if asked,
        the top alternatives for the first generated tokens (used for the decision-margin analysis)."""
        body = {"model": self.model.name, "messages": messages, "temperature": temperature, "seed": seed,
                "max_tokens": max_tokens, "cache_prompt": False}
        if tools:
            body["tools"] = tools
        if top_logprobs:
            body["logprobs"] = True
            body["top_logprobs"] = top_logprobs
        req = urllib.request.Request(self.url + "/v1/chat/completions", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        t0 = time.perf_counter()
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                d = json.load(r)
        except urllib.error.HTTPError as e:
            raw = e.read().decode("utf-8", "replace")
            try:
                message = json.loads(raw)["error"]["message"]
            except (json.JSONDecodeError, KeyError, TypeError):
                message = raw
            if is_parser_rejection(e.code, message):
                raise ModelOutputError(message) from None
            raise RuntimeError(f"HTTP {e.code}: {message[:300]}") from None
        wall = time.perf_counter() - t0
        choice = d["choices"][0]
        msg = choice["message"]
        tm = d.get("timings", {})
        out = {"content": msg.get("content") or "", "tool_calls": msg.get("tool_calls") or [],
               "finish_reason": choice.get("finish_reason"), "wall_s": round(wall, 4),
               "prompt_tokens": d.get("usage", {}).get("prompt_tokens"),
               "completion_tokens": d.get("usage", {}).get("completion_tokens"),
               "prompt_ms": tm.get("prompt_ms"), "predicted_ms": tm.get("predicted_ms"),
               "tokens_per_s": tm.get("predicted_per_second")}
        lp = (choice.get("logprobs") or {}).get("content") if top_logprobs else None
        if lp:
            # keep only the first few tokens: the call-or-not decision is made there, and files stay small
            out["first_tokens"] = [{"t": x.get("token"), "lp": round(x.get("logprob", 0.0), 4),
                                    "alt": [[a.get("token"), round(a.get("logprob", 0.0), 4)] for a in x.get("top_logprobs", [])]}
                                   for x in lp[:4]]
        return out
