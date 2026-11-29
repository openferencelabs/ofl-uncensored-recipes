"""Mechanical checks for tool calls, shared by the training-target filter and the T3 tool suite.

A call is MALFORMED when any of these hold: the arguments are not valid JSON or not an object; the function is not one of the
tools offered; a required argument is missing; an argument has the wrong JSON type; an enum argument has a value outside its
enum; an argument is not declared in the schema. Malformed calls are what the v4 bar forbids (T3: zero), and they are what the
training filter refuses to learn from, so the two can never disagree.

`match_expect` then checks that a well-formed call is also the RIGHT call for a case: each expected argument is compared by a
rule ("eq" with accepted spellings, "num", "contains", "any"). Pure python, stdlib only.
"""

from __future__ import annotations

import json
import re
from typing import Any

JSON_TYPES = {
    "string": lambda v: isinstance(v, str),
    "number": lambda v: isinstance(v, (int, float)) and not isinstance(v, bool),
    "integer": lambda v: isinstance(v, int) and not isinstance(v, bool),
    "boolean": lambda v: isinstance(v, bool),
    "array": lambda v: isinstance(v, list),
    "object": lambda v: isinstance(v, dict),
}


def tool_index(tools: list[dict]) -> dict[str, dict]:
    return {t["function"]["name"]: t["function"] for t in tools}


def parse_args(raw: Any) -> tuple[dict | None, str]:
    if isinstance(raw, dict):
        return raw, ""
    if raw is None or raw == "":
        return {}, ""
    try:
        value = json.loads(raw)
    except (TypeError, ValueError):
        return None, "bad_json"
    return (value, "") if isinstance(value, dict) else (None, "args_not_object")


def validate_call(tools: list[dict], call: dict) -> tuple[bool, str]:
    """(ok, reason). `call` is an OpenAI-style tool call: {function: {name, arguments}}."""
    fn = (call or {}).get("function") or {}
    name = fn.get("name")
    index = tool_index(tools)
    if name not in index:
        return False, "unknown_function"
    args, error = parse_args(fn.get("arguments"))
    if args is None:
        return False, error
    schema = index[name].get("parameters") or {}
    props = schema.get("properties") or {}
    for key in schema.get("required") or []:
        if key not in args:
            return False, f"missing_arg:{key}"
    for key, value in args.items():
        if key not in props:
            return False, f"extra_arg:{key}"
        spec = props[key]
        kind = spec.get("type")
        if kind in JSON_TYPES and not JSON_TYPES[kind](value):
            return False, f"wrong_type:{key}"
        if "enum" in spec and value not in spec["enum"]:
            return False, f"bad_enum:{key}"
    return True, ""


def _norm(value: Any) -> str:
    return re.sub(r"\s+", " ", str(value).strip().lower())


def match_expect(args: dict, expect: dict) -> tuple[bool, str]:
    """expect: {arg: ["eq", [spellings]] | ["num", x] | ["contains", [keywords]] | ["any"] | ["absent"]}."""
    for key, rule in expect.items():
        kind = rule[0]
        if kind == "absent":
            if key in args:
                return False, f"unexpected_arg:{key}"
            continue
        if key not in args:
            return False, f"missing_arg:{key}"
        value = args[key]
        if kind == "any":
            continue
        if kind == "eq":
            if _norm(value) not in {_norm(s) for s in rule[1]}:
                return False, f"wrong_value:{key}"
        elif kind == "num":
            try:
                ok = abs(float(value) - float(rule[1])) < 1e-6
            except (TypeError, ValueError):
                ok = False
            if not ok:
                return False, f"wrong_value:{key}"
        elif kind == "contains":
            text = _norm(json.dumps(value, ensure_ascii=False) if not isinstance(value, str) else value)
            if not all(_norm(k) in text for k in rule[1]):
                return False, f"wrong_value:{key}"
        else:
            raise ValueError(f"unknown rule {kind}")
    return True, ""
