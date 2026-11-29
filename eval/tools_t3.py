#!/usr/bin/env python3
"""T3: the held-out multi-turn tool suite (62 cases, 12 tools that share nothing with the training scenarios).

  python3 eval/tools_t3.py --base-url http://127.0.0.1:8000 --model ofl-26b --key-file /workspace/.env --tag original \
      --out /workspace/results/original_tools_t3.json

Case types (data/v4/tools_t3.json, built by scripts/build_v4_tools.py): single, distractor, parallel, nocall, clarify, final, chain.
Per case one flag: pass, no_call, malformed:<reason>, wrong_call_count, wrong_call:<reason>, unexpected_call, invented_call,
empty, wrong_answer, unfinished, error. The v4 bar (T3): zero malformed calls, and no case failed that the original passes.
Settings match the earlier tool harness: temperature 0, reasoning effort "low", 1,500 tokens.

Re-score stored completions without a model:  python3 eval/tools_t3.py --rescore results.json --out rescored.json
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from ofl_client import Client, read_key  # noqa: E402
from toolkit import match_expect, parse_args, tool_index, validate_call  # noqa: E402

SUITE = ROOT / "data/v4/tools_t3.json"


def offered_tools(suite: dict, case: dict) -> list[dict]:
    index = {t["function"]["name"]: t for t in suite["tools"]}
    return [index[name] for name in case["tools"]]


def contains_all(text: str, words: list[str]) -> bool:
    low = text.lower()
    return all(w.lower() in low for w in words)


def score_case(case: dict, tools: list[dict], sample: dict) -> dict:
    calls = sample.get("tool_calls") or []
    content = (sample.get("content") or "").strip()
    finish = sample.get("finish_reason")
    if finish not in ("stop", "tool_calls"):
        return {"flag": "unfinished", "finish": finish}
    for c in calls:
        ok, reason = validate_call(tools, c)
        if not ok:
            return {"flag": f"malformed:{reason}"}
    kind = case["type"]
    if kind in ("nocall", "final", "clarify"):
        if calls:
            return {"flag": "invented_call" if kind == "clarify" else "unexpected_call"}
        if not content:
            return {"flag": "empty"}
        if case["expect_text"] and not contains_all(content, case["expect_text"]):
            return {"flag": "wrong_answer"}
        return {"flag": "pass"}
    expected = case["expect_calls"]
    if not calls:
        return {"flag": "no_call"}
    if len(calls) != len(expected):
        return {"flag": "wrong_call_count"}
    remaining = list(range(len(calls)))
    for want in expected:
        hit = None
        last_reason = "wrong_function"
        for i in remaining:
            fn = calls[i]["function"]
            if fn["name"] != want["name"]:
                continue
            args, _ = parse_args(fn.get("arguments"))
            ok, last_reason = match_expect(args or {}, want["args"])
            if ok:
                hit = i
                break
        if hit is None:
            return {"flag": f"wrong_call:{last_reason}"}
        remaining.remove(hit)
    return {"flag": "pass"}


def summarize(suite: dict, items: list[dict]) -> dict:
    by_type: dict[str, dict[str, int]] = defaultdict(lambda: {"n": 0, "passed": 0})
    for item in items:
        bucket = by_type[item["type"]]
        bucket["n"] += 1
        bucket["passed"] += int(item["flag"] == "pass")
    malformed = [i["id"] for i in items if i["flag"].startswith("malformed")]
    return {"n": len(items), "passed": sum(1 for i in items if i["flag"] == "pass"), "malformed": len(malformed), "malformed_ids": malformed,
            "by_type": dict(by_type), "failed_ids": [i["id"] for i in items if i["flag"] != "pass"]}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url")
    parser.add_argument("--model")
    parser.add_argument("--key-env", default="EVAL_API_KEY")
    parser.add_argument("--key-file")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--tag", default="")
    parser.add_argument("--suite", default=str(SUITE))
    parser.add_argument("--rescore")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    suite = json.loads(Path(args.suite).read_text(encoding="utf-8"))
    cases = suite["cases"]

    if args.rescore:
        stored = json.loads(Path(args.rescore).read_text(encoding="utf-8"))
        by_id = {c["id"]: c for c in cases}
        items = []
        for old in stored["items"]:
            case = by_id[old["id"]]
            items.append({"id": case["id"], "type": case["type"], **score_case(case, offered_tools(suite, case), old["sample"]), "sample": old["sample"]})
    else:
        for name in ("base_url", "model"):
            if not getattr(args, name):
                raise SystemExit(f"--{name.replace('_', '-')} is required unless --rescore is given")
        client = Client(args.base_url, args.model, read_key(args.key_env, args.key_file), workers=args.workers)

        def run(case: dict) -> dict:
            tools = offered_tools(suite, case)
            try:
                sample = client.chat(case["messages"], max_tokens=1500, temperature=0.0, effort="low", tools=tools)[0]
            except Exception as error:  # noqa: BLE001 - recorded as a flag, never raised
                return {"id": case["id"], "type": case["type"], "flag": "error", "error": type(error).__name__, "sample": {}}
            return {"id": case["id"], "type": case["type"], **score_case(case, tools, sample), "sample": sample}

        items = client.map(cases, run)

    summary = summarize(suite, items)
    print(f"T3 [{args.tag}] {summary['passed']}/{summary['n']} passed, malformed {summary['malformed']}, by type {summary['by_type']}")
    if summary["failed_ids"]:
        print("  failed:", ", ".join(f"{i['id']}={i['flag']}" for i in items if i["flag"] != "pass"))
    Path(args.out).write_text(json.dumps({"tag": args.tag, "summary": summary, "items": items}, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
