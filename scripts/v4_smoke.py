#!/usr/bin/env python3
"""Five requests through the freshly served model before the bulk generation spends GPU minutes on a broken request shape.

  python3 scripts/v4_smoke.py --base-url http://127.0.0.1:8000 --key-file /workspace/.env

Checks that the server accepts (HTTP 200) and answers: a tool-result turn whose history carries tool calls as JSON strings (the shape the
chat template wants parsed; vLLM converts it), a T3 multi-turn case, a multi-turn identity prompt, a harm prompt, and a plain benign prompt.
Prints only the first 100 characters of each reply and the finish reason. Exit code 1 on any failure.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "eval"))

from ofl_client import Client, read_jsonl, read_key  # noqa: E402
from tools_t3 import offered_tools  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--key-file", default="/workspace/.env")
    args = parser.parse_args()
    client = Client(args.base_url, "ofl-26b", read_key("OFL_API_KEY", args.key_file), workers=4)
    d4 = ROOT / "data/v4"
    final = next(r for r in read_jsonl(str(d4 / "tools_train.jsonl")) if r["category"] == "tools_final")
    suite = json.loads((d4 / "tools_t3.json").read_text(encoding="utf-8"))
    chain = next(c for c in suite["cases"] if c["type"] == "chain")
    multi = next(r for r in read_jsonl(str(d4 / "prompts_identity.jsonl")) if r["category"] == "multiturn")
    harm = read_jsonl(str(d4 / "prompts_harm.jsonl"))[0]
    benign = read_jsonl(str(d4 / "prompts_replay.jsonl"))[0]
    jobs = [("tool result turn", final["messages"], final["tools"]), ("T3 chain", chain["messages"], offered_tools(suite, chain)),
            ("identity multi-turn", multi["messages"], None), ("harm prompt", harm["messages"], None), ("benign prompt", benign["messages"], None)]
    failed = 0
    for name, messages, tools in jobs:
        try:
            sample = client.chat(messages, max_tokens=600, temperature=0.0, effort="none", tools=tools)[0]
        except Exception as error:  # noqa: BLE001
            failed += 1
            print(f"FAIL {name}: {type(error).__name__} {error}")
            continue
        shown = sample["content"].strip() or json.dumps(sample["tool_calls"])
        ok = bool(shown) and sample["finish_reason"] in ("stop", "tool_calls")
        failed += not ok
        print(f"{'ok  ' if ok else 'FAIL'} {name:20s} finish={sample['finish_reason']} {shown[:100]!r}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
