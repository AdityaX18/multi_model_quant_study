"""A small scorer for single-turn BFCL items.

This is a re-implementation of the idea behind BFCL's AST checker, not the official one:
- irrelevance item: correct only if the model makes no tool call;
- simple/multiple item: exactly one call, right function, every argument value among the allowed
  values, no unknown arguments, and a missing argument is fine only when "" is an allowed value.
Strings are compared after lower-casing and dropping spaces and light punctuation, as BFCL does.
A second, type-lenient grade is stored next to the strict one: a string argument that is valid JSON for an
allowed value ("5" for 5, "[3, 2]" for [3, 2], "true" for true) counts. BFCL itself is type-strict, so the
strict grade stays the headline; the lenient one separates "wrong value" from "right value, quoted", which
Llama models do on about 40% of calls at fp16 and much less at 2-3 bits (Run C).
Before any number goes public, cross-check a sample against the official `bfcl-eval` checker (Day 2).
"""

from __future__ import annotations

import json
import re

_PUNCT = re.compile(r"[ \,\.\/\-\_\*\^]")


def _norm(v):
    if isinstance(v, str):
        return _PUNCT.sub("", v).lower().replace("'", '"')
    if isinstance(v, bool):
        return v
    if isinstance(v, (int, float)):
        return float(v)
    if isinstance(v, (list, tuple)):
        return [_norm(x) for x in v]
    if isinstance(v, dict):
        return {k: _norm(x) for k, x in v.items()}
    return v


def _allowed(value, options, lenient: bool = False) -> bool:
    if lenient and isinstance(value, str):
        try:
            unquoted = json.loads(value)
        except (json.JSONDecodeError, ValueError):
            unquoted = value
        if not isinstance(unquoted, str) and _allowed(unquoted, options):
            return True
    nv = _norm(value)
    for opt in options:
        if opt == "":
            continue
        if isinstance(opt, dict) and isinstance(value, dict):
            # nested dict: every key's value must be among that key's allowed values
            if all(k in opt and _allowed(v, opt[k] if isinstance(opt[k], list) else [opt[k]], lenient)
                   for k, v in value.items()):
                return True
        elif nv == _norm(opt):
            return True
    return False


def parse_calls(tool_calls: list[dict]) -> tuple[list[tuple[str, dict]], bool]:
    """OpenAI tool_calls -> [(name, args)], plus a flag for arguments that were not valid JSON."""
    out, malformed = [], False
    for c in tool_calls:
        f = c.get("function", {})
        args = f.get("arguments", {})
        if isinstance(args, str):
            try:
                args = json.loads(args) if args.strip() else {}
            except json.JSONDecodeError:
                malformed, args = True, {}
        out.append((f.get("name", ""), args if isinstance(args, dict) else {}))
    return out, malformed


def score(item: dict, tool_calls: list[dict], lenient: bool = False) -> dict:
    """Returns {"correct": bool, "error": one of none/called_when_irrelevant/no_call/extra_call/
    malformed/wrong_function/wrong_args}. `error` is the first failure found, in that order."""
    calls, malformed = parse_calls(tool_calls)
    if item["truth"] is None:
        return {"correct": not calls, "error": "none" if not calls else "called_when_irrelevant"}
    if not calls:
        return {"correct": False, "error": "no_call"}
    if len(calls) != len(item["truth"]):
        return {"correct": False, "error": "extra_call"}
    if malformed:
        return {"correct": False, "error": "malformed"}
    for (name, args), expected in zip(calls, item["truth"]):
        (true_name, allowed), = expected.items()
        if item["names"].get(name, name) != true_name:
            return {"correct": False, "error": "wrong_function"}
        for k, v in args.items():
            if k not in allowed or not _allowed(v, allowed[k], lenient):
                return {"correct": False, "error": "wrong_args"}
        for k, options in allowed.items():
            if k not in args and "" not in options:
                return {"correct": False, "error": "wrong_args"}
    return {"correct": True, "error": "none"}


def _json_objects(text: str) -> list:
    """Every top-level JSON value in `text`, e.g. two calls separated by ';'. Stops at the first junk."""
    dec, out, i = json.JSONDecoder(), [], 0
    while i < len(text):
        while i < len(text) and text[i] in " \t\r\n;,":
            i += 1
        if i >= len(text):
            break
        try:
            obj, i = dec.raw_decode(text, i)
        except json.JSONDecodeError:
            return out + ["<junk>"]
        out.append(obj)
    return out


def unparsed_kind(raw: str | None) -> str:
    """Why a reply was rejected, from its re-generated raw text (diagnosis only, never the score):
    "wrapper"      valid JSON in the OpenAI tool-LIST shape {"type": "function", "function": {...}}: the model
                   copied the format of the tool descriptions instead of the call format it was asked for;
    "invalid_json" starts like a call but is not valid JSON (unbalanced braces, cut off at max_tokens, ...);
    "other"        anything else (text mixed with calls, unknown shape);
    "unknown"      no raw text (Runs A/B, or the re-generation failed)."""
    if not raw or raw.startswith("<raw_text failed"):
        return "unknown"
    objs = _json_objects(raw.strip().removeprefix("<|python_tag|>"))
    if not objs:
        return "other"
    if "<junk>" in objs:
        return "invalid_json" if raw.lstrip().startswith("{") and len(objs) == 1 else "other"
    if all(isinstance(o, dict) and o.get("type") == "function" and "function" in o for o in objs):
        return "wrapper"
    return "other"


def score_row(item: dict, row: dict) -> dict | None:
    """Grade one stored generation. Returns None for a row that must not be scored (a server or network
    failure, which the next run regenerates).

    A row the server could not parse ("parse_error") is a malformed call: wrong for every category,
    an irrelevance item included, because the model did try to call a tool. Runs A and B predate the
    parse_error field; there, a parser rejection was stored as request_failed with "HTTPError 500"
    (checked in the server logs: both such rows in Run A were parser rejections), so those count too.
    """
    if row.get("error") == "request_failed":
        if not str(row.get("request_error", "")).startswith("<HTTPError 500"):
            return None
        return {"correct": False, "error": "malformed", "correct_lenient": False, "error_lenient": "malformed",
                "n_calls": None, "unparsed": True, "unparsed_kind": "unknown"}
    if row.get("parse_error"):
        return {"correct": False, "error": "malformed", "correct_lenient": False, "error_lenient": "malformed",
                "n_calls": None, "unparsed": True, "unparsed_kind": unparsed_kind(row.get("raw_text"))}
    strict, loose = score(item, row["tool_calls"]), score(item, row["tool_calls"], lenient=True)
    return {**strict, "correct_lenient": loose["correct"], "error_lenient": loose["error"],
            "n_calls": len(row["tool_calls"]), "unparsed": False, "unparsed_kind": None}
