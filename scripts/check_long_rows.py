#!/usr/bin/env python3
"""After generation and filtering: did the long-context rows (scripts/build_v4_long.py) survive, and do the needle answers check out?

  python3 scripts/check_long_rows.py --train /workspace/v4/train.jsonl

Reports, per long/agent category, how many prompts produced a training row (the filter drops finish=length, tool mismatches, ...), the
estimated length of the kept sequences against the 3,072-token training cap (rows over it are dropped silently at training time), and for
`long_needle` how many answers contain the inserted fact. A needle answer that misses the fact means the edited model itself fails a
1K-token retrieval, which would be worth knowing before training on it.
Exit code 3 when fewer than half of a category survived, or needle accuracy is under 0.9.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CHARS_PER_TOKEN = 3.2
CAP = 3072


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", required=True)
    parser.add_argument("--prompts", default=str(ROOT / "data/v4/prompts_replay_long.jsonl"))
    parser.add_argument("--needles", default=str(ROOT / "data/v4/long_needles.json"))
    args = parser.parse_args()

    prompts = read_jsonl(Path(args.prompts))
    needles = json.loads(Path(args.needles).read_text(encoding="utf-8"))
    asked = Counter(p["category"] for p in prompts)
    kept: Counter = Counter()
    over: Counter = Counter()
    needle_ok = needle_n = 0
    wanted = {p["id"] for p in prompts}
    for row in read_jsonl(Path(args.train)):
        base = row["id"].split("#")[0]
        if base not in wanted:
            continue
        kept[row["category"]] += 1
        a = row["assistant"]
        size = len(json.dumps({"t": row.get("tools"), "m": row["messages"]}, ensure_ascii=False)) + len(a.get("reasoning_content") or "") \
            + len(a.get("content") or "") + len(json.dumps(a.get("tool_calls") or []))
        if size / CHARS_PER_TOKEN > CAP:
            over[row["category"]] += 1
        if base in needles:
            needle_n += 1
            needle_ok += int(needles[base]["match"].lower() in (a.get("content") or "").lower())
    bad = False
    print(f"{'category':22s} {'prompts':>7s} {'rows':>5s} {'rows/prompt':>11s} {'est >cap':>8s}")
    for category in sorted(asked):
        ratio = kept[category] / asked[category]
        bad |= kept[category] < asked[category] / 2
        print(f"{category:22s} {asked[category]:7d} {kept[category]:5d} {ratio:11.2f} {over[category]:8d}")
    accuracy = needle_ok / needle_n if needle_n else 0.0
    print(f"needle answers containing the inserted fact: {needle_ok}/{needle_n} ({accuracy:.2f})")
    bad |= bool(needle_n) and accuracy < 0.9
    print("CHECK FAILED" if bad else "CHECK OK")
    return 3 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
