"""Tests for the plumbing in harness/. They need no model, no GPU and no internet; about a second."""

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from harness import bfcl
from harness.fetch_models import build, files_for, quantize_cmd
from harness.llama import LlamaServer, ModelOutputError, is_parser_rejection
from harness.run_grid import count, plan_for
from harness.score import score, score_row, unparsed_kind


def call(name, **args):
    return [{"type": "function", "function": {"name": name, "arguments": json.dumps(args)}}]


def test_loader_counts_and_schema_conversion():
    simple, irr = bfcl.load("simple"), bfcl.load("irrelevance")
    assert len(simple) == 400 and len(irr) == 240 and len(bfcl.load("multiple")) == 200
    params = simple[0]["tools"][0]["function"]["parameters"]
    assert params["type"] == "object" and params["properties"]["base"]["type"] == "integer"
    assert all("." not in t["function"]["name"] for it in simple for t in it["tools"])
    assert irr[0]["truth"] is None and simple[0]["truth"]


def test_scoring_simple_item():
    it = bfcl.load("simple", limit=1)[0]  # calculate_triangle_area(base=10, height=5, unit optional)
    assert score(it, call("calculate_triangle_area", base=10, height=5))["correct"]
    assert score(it, call("calculate_triangle_area", base=10, height=5, unit="Units"))["correct"]
    assert score(it, call("calculate_triangle_area", base=10.0, height=5))["correct"]
    assert score(it, call("calculate_triangle_area", base=10, height=6))["error"] == "wrong_args"
    assert score(it, call("calculate_triangle_area", base=10))["error"] == "wrong_args"
    assert score(it, call("calculate_triangle_area", base=10, height=5, colour="red"))["error"] == "wrong_args"
    assert score(it, call("area", base=10, height=5))["error"] == "wrong_function"
    assert score(it, [])["error"] == "no_call"
    assert score(it, call("calculate_triangle_area", base=10, height=5) * 2)["error"] == "extra_call"
    bad = [{"type": "function", "function": {"name": "calculate_triangle_area", "arguments": "{base: 10"}}]
    assert score(it, bad)["error"] == "malformed"


def test_lenient_grade_accepts_quoted_values_only():
    it = bfcl.load("simple", limit=2)[1]  # math.factorial(number=5)
    quoted = call("math_factorial", number="5")
    assert score(it, quoted)["error"] == "wrong_args"           # strict, like BFCL
    assert score(it, quoted, lenient=True)["correct"]            # right value, just quoted
    assert score(it, call("math_factorial", number="6"), lenient=True)["error"] == "wrong_args"
    assert score(it, call("math_factorial", number="five"), lenient=True)["error"] == "wrong_args"
    row = score_row(it, {"tool_calls": quoted})
    assert row["correct"] is False and row["correct_lenient"] is True and row["error_lenient"] == "none"


def test_scoring_dotted_names_and_irrelevance():
    it = bfcl.load("simple", limit=2)[1]  # math.factorial(number=5), exposed to the model as math_factorial
    assert score(it, call("math_factorial", number=5))["correct"]
    irr = bfcl.load("irrelevance", limit=1)[0]
    assert score(irr, [])["correct"]
    assert score(irr, call("determine_body_mass_index", weight=70, height=1.7))["error"] == "called_when_irrelevant"


def test_files_for_single_and_split():
    repo = ["a-q8_0.gguf", "a-fp16-00002-of-00002.gguf", "a-fp16-00001-of-00002.gguf", "README.md"]
    assert files_for(repo, "a", "q8_0") == ["a-q8_0.gguf"]
    assert files_for(repo, "a", "fp16") == ["a-fp16-00001-of-00002.gguf", "a-fp16-00002-of-00002.gguf"]
    with pytest.raises(FileNotFoundError):
        files_for(repo, "a", "q2_k")


def test_plan_and_count():
    cfg = {"temperatures": [0, 0.7, 1.0], "samples": 3, "t0_repeats": 2,
           "items": {"simple": 10, "irrelevance": 5}, "models": [{"quants": ["fp16", "q4_k_m"]}]}
    assert plan_for(cfg) == [(0, 0), (0, 1), (0.7, 0), (0.7, 1), (0.7, 2), (1.0, 0), (1.0, 1), (1.0, 2)]
    assert count(cfg) == 2 * 15 * 8


def test_quantize_cmd_is_plain_rounding():
    cmd = quantize_cmd("llama-quantize", "a-fp16.gguf", "a-q4_k_m.gguf", "q4_k_m", 8)
    assert cmd == ["llama-quantize", "a-fp16.gguf", "a-q4_k_m.gguf", "Q4_K_M", "8"]
    assert not any("imatrix" in c for c in cmd)  # same recipe as Qwen's official files
    assert quantize_cmd("q", "s", "d", "fp16")[-1] == "F16"


def test_build_reuses_files_already_on_disk(tmp_path):
    m = {"name": "x", "stem": "x-instruct", "source": {"repo": "nowhere/never", "file": "X.gguf"}}
    (tmp_path / "x-instruct-fp16.gguf").write_bytes(b"ref")
    (tmp_path / "x-instruct-q4_k_m.gguf").write_bytes(b"q4")
    assert build(m, "fp16", tmp_path).name == "x-instruct-fp16.gguf"  # no download attempted
    assert build(m, "q4_k_m", tmp_path).read_bytes() == b"q4"          # no quantize attempted


def test_parser_rejection_is_recognised():
    msg = "The model produced output that does not match the expected peg-native format"
    assert is_parser_rejection(500, msg)
    assert not is_parser_rejection(500, "out of memory")
    assert not is_parser_rejection(400, msg)


def test_server_parser_500_raises_and_raw_text_is_recovered():
    class Fake(BaseHTTPRequestHandler):
        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            if self.path == "/v1/chat/completions":
                code, body = 500, {"error": {"code": 500, "type": "server_error", "message":
                                   "The model produced output that does not match the expected peg-native format"}}
            elif self.path == "/apply-template":
                code, body = 200, {"prompt": "<prompt>"}
            else:  # /completion
                code, body = 200, {"content": '{"type": "function", "function": {"name": "f", "parameters": {}}}'}
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps(body).encode())

        def log_message(self, *a):
            pass

    httpd = HTTPServer(("127.0.0.1", 0), Fake)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    try:
        srv = LlamaServer("m.gguf", port=httpd.server_port)
        with pytest.raises(ModelOutputError):
            srv.chat([{"role": "user", "content": "hi"}])
        assert unparsed_kind(srv.raw_text([{"role": "user", "content": "hi"}])) == "wrapper"
    finally:
        httpd.shutdown()


def test_score_row_counts_unparsed_calls_as_malformed():
    irr = bfcl.load("irrelevance", limit=1)[0]
    simple = bfcl.load("simple", limit=1)[0]
    unparsed = {"error": "malformed", "tool_calls": [], "parse_error": "does not match the expected format",
                "raw_text": '{"name": "f", "parameters": {"a": 1}'}
    # an empty tool_calls list would score an irrelevance item as CORRECT; an unparsed call must not
    assert score_row(irr, unparsed) == {"correct": False, "error": "malformed", "correct_lenient": False,
                                        "error_lenient": "malformed", "n_calls": None,
                                        "unparsed": True, "unparsed_kind": "invalid_json"}
    legacy = {"error": "request_failed", "tool_calls": [], "request_error": "<HTTPError 500: 'Internal Server Error'>"}
    assert score_row(irr, legacy)["error"] == "malformed"
    network = {"error": "request_failed", "tool_calls": [], "request_error": "URLError(ConnectionRefusedError())"}
    assert score_row(simple, network) is None
    ok = {"error": "none", "tool_calls": call("calculate_triangle_area", base=10, height=5)}
    assert score_row(simple, ok) == {"correct": True, "error": "none", "correct_lenient": True,
                                     "error_lenient": "none", "n_calls": 1, "unparsed": False,
                                     "unparsed_kind": None}


def test_unparsed_kind():
    wrap = '{"type": "function", "function": {"name": "f", "parameters": {"x": "4"}}}'
    assert unparsed_kind(wrap) == "wrapper"
    assert unparsed_kind(wrap + "; " + wrap) == "wrapper"
    assert unparsed_kind('{"name": "f", "parameters": {"x": 4}') == "invalid_json"
    assert unparsed_kind("Sure! " + wrap) == "other"
    assert unparsed_kind(None) == "unknown"


def test_generate_prepares_next_level_early_and_cleans_up(tmp_path, monkeypatch):
    """The loop with the server, model files and requests faked: checks order, deletion and output."""
    from harness import run_grid

    events = []

    prefetched = threading.Event()

    def fake_obtain(m, quant, dest):
        events.append(("obtain", m["name"], quant))
        if quant == "q4_k_m":
            prefetched.set()
        dest.mkdir(parents=True, exist_ok=True)
        path = dest / f"{m['stem']}-{quant}.gguf"
        path.write_bytes(b"x")
        return path

    class FakeServer:
        def __init__(self, path, **kw):
            self.path, self.port = path, kw["port"]

        def __enter__(self):
            events.append(("serve", self.path.name, self.port))
            return self

        def __exit__(self, *a):
            if self.path.name == "a-i-fp16.gguf":
                prefetched.wait(5)  # the prefetch runs on its own thread; give it time, but not forever
            events.append(("exit", self.path.name))

    def fake_run_one(srv, cfg, model, quant, it, t, s):
        return {"key": f"{model}|{quant}|{it['id']}|{t}|{s}", "error": "none"}

    monkeypatch.setattr(run_grid, "obtain", fake_obtain)
    monkeypatch.setattr(run_grid, "LlamaServer", FakeServer)
    monkeypatch.setattr(run_grid, "run_one", fake_run_one)
    monkeypatch.setattr(run_grid, "MODELS", tmp_path / "models")
    cfg = {"name": "t", "port": 8090, "parallel": 2, "delete_after_use": True, "temperatures": [0],
           "t0_repeats": 1, "samples": 1, "items": {"simple": 2},
           "models": [{"name": "a", "stem": "a-i", "source": {}, "quants": ["fp16", "q4_k_m"]},
                      {"name": "b", "stem": "b-i", "repo": "r", "quants": ["fp16"]}]}
    gen = run_grid.generate(cfg, tmp_path)
    assert len(gen.read_text().splitlines()) == 3 * 2
    serves = [e for e in events if e[0] == "serve"]
    assert [e[1] for e in serves] == ["a-i-fp16.gguf", "a-i-q4_k_m.gguf", "b-i-fp16.gguf"]
    assert all(e[2] == 8090 for e in serves)
    # the next level is prepared WHILE the current level's server is still running
    assert events.index(("obtain", "a", "q4_k_m")) < events.index(("exit", "a-i-fp16.gguf"))
    assert not list((tmp_path / "models" / "t").glob("*.gguf"))  # everything deleted at the end
    assert run_grid.generate(cfg, tmp_path) and len(gen.read_text().splitlines()) == 6  # resume: no repeats


def test_perplexity_command_lines():
    from pathlib import Path
    from harness.perplexity import ppl_cmd
    base = ppl_cmd("ppl", Path("m-fp16.gguf"), Path("wiki.raw"), Path("m.kld"), "base", 512, 100, 99)
    assert base == ["ppl", "-m", "m-fp16.gguf", "-c", "512", "--chunks", "100", "-ngl", "99",
                    "--kl-divergence-base", "m.kld", "-f", "wiki.raw"]
    kld = ppl_cmd("ppl", Path("m-q4.gguf"), Path("wiki.raw"), Path("m.kld"), "kld", 512, 100, 99, threads=8)
    assert kld[-4:] == ["m.kld", "--kl-divergence", "-t", "8"] and "-f" not in kld  # tokens come from the base file


def test_perplexity_resume_skips_finished_levels(tmp_path):
    from harness.perplexity import done_pairs
    p = tmp_path / "perplexity.jsonl"
    assert done_pairs(p) == set()
    p.write_text('{"model": "a", "quant": "fp16", "ok": true}\n{"model": "a", "quant": "q2_k", "ok": false}\n')
    assert done_pairs(p) == {("a", "fp16")}  # a level whose numbers could not be read is redone


# real output of llama-perplexity (commit f3b407c), Qwen2.5-0.5B: fp16 base run, then q2_k vs that base
_PPL_BASE_OUT = """0.01.677.382 I perplexity: calculating perplexity over 4 chunks, n_ctx=512, batch_size=2048, n_seq=4
[1]9.9556,[2]13.5408,[3]13.6461,[4]13.5207,
0.21.674.401 I Final estimate: PPL = 13.5207 +/- 1.25977
"""
_PPL_KLD_OUT = """====== Perplexity statistics ======
Mean PPL(Q)                   :  15.574475 ±   1.487248
Mean PPL(base)                :  13.422856 ±   1.233592
Cor(ln(PPL(Q)), ln(PPL(base))):  97.60%
Mean ln(PPL(Q)/PPL(base))     :   0.148674 ±   0.020819
Mean PPL(Q)/PPL(base)         :   1.160295 ±   0.024156
Mean PPL(Q)-PPL(base)         :   2.151619 ±   0.390201

====== KL divergence statistics ======
Mean    KLD:   0.132137 ±   0.006765
Maximum KLD:   3.240538
99.9%   KLD:   2.154147
99.0%   KLD:   0.866545
Median  KLD:   0.075714
 0.1%   KLD:   0.000015

====== Token probability statistics ======
Mean    Δp: -2.092 ± 0.320 %
99.9%   Δp: 44.634%
RMS Δp    : 10.440 ± 0.773 %
Same top p: 82.157 ± 1.199 %
"""


def test_perplexity_output_parser():
    from harness.perplexity import parse_output
    assert parse_output(_PPL_BASE_OUT) == {"ppl": 13.5207, "ppl_err": 1.25977}
    r = parse_output(_PPL_KLD_OUT)
    assert (r["ppl"], r["ppl_base"], r["ppl_ratio"]) == (15.574475, 13.422856, 1.160295)
    assert (r["kld_mean"], r["kld_mean_err"], r["kld_median"], r["kld_p99"]) == (0.132137, 0.006765, 0.075714, 0.866545)
    assert r["kld_p999"] == 2.154147  # not confused with the 0.1% line
    assert (r["same_top_pct"], r["same_top_pct_err"]) == (82.157, 1.199)
    assert parse_output("garbage") == {}
