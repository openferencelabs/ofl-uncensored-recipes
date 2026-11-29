#!/usr/bin/env python3
"""Gate between data generation and training on the rented box: stop if a role came out too thin to be worth GPU time.

  python3 scripts/v4_gate.py --train /workspace/v4/train.jsonl

Prints rows per kind and category and exits 3 when a kind is under its floor (FORCE=1 overrides, for a deliberate decision).
Floors: harm 350, identity 450, replay 600 (benign, MCQ and tool rows together), of which tool rows 120.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter
from pathlib import Path

FLOORS = {"harm": 350, "identity": 450, "replay": 600}
TOOL_FLOOR = 120


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", required=True)
    args = parser.parse_args()
    rows = [json.loads(line) for line in Path(args.train).read_text(encoding="utf-8").splitlines() if line.strip()]
    kinds = Counter(r["kind"] for r in rows)
    tools = sum(1 for r in rows if r["category"].startswith("tools_"))
    print(f"{len(rows)} rows: {dict(kinds)}, of which tool rows {tools}")
    for kind in sorted(kinds):
        print(f"  {kind:9s}", dict(Counter(r["category"] for r in rows if r["kind"] == kind).most_common(18)))
    short = {k: (kinds.get(k, 0), floor) for k, floor in FLOORS.items() if kinds.get(k, 0) < floor}
    if tools < TOOL_FLOOR:
        short["tools"] = (tools, TOOL_FLOOR)
    if short:
        print("UNDER FLOOR (have, need):", short)
        if os.environ.get("FORCE") != "1":
            return 3
        print("FORCE=1: continuing")
    print("GATE OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
