#!/usr/bin/env python3
"""Compare a training file against a reference build and FAIL on a coverage regression.

Written after v5 lost the 436 legacy identity prompts (837 identity rows instead of 1304) and every existing check passed:
`v4_gate.py` only tests row counts against low floors, so a 25% drop in a category is invisible to it. This script compares
CATEGORY BY CATEGORY against a previous build, which is what would have caught it before an hour of GPU time was spent.

  python3 scripts/check_coverage.py --candidate /workspace/v7/train.jsonl --reference /workspace/v6/train.jsonl

Exit 1 if any category drops by more than --max-drop (default 10%) of the reference count, or disappears entirely.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path


def counts(path: Path) -> tuple[Counter, Counter]:
    by_cat, by_kind = Counter(), Counter()
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        by_cat[f"{row['kind']}/{row['category']}"] += 1
        by_kind[row["kind"]] += 1
    return by_cat, by_kind


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidate", required=True)
    parser.add_argument("--reference", required=True)
    parser.add_argument("--max-drop", type=float, default=0.10, help="allowed fractional drop per category")
    args = parser.parse_args()

    cand_cat, cand_kind = counts(Path(args.candidate))
    ref_cat, ref_kind = counts(Path(args.reference))

    problems = []
    print(f"{'category':40s} {'reference':>9s} {'candidate':>9s} {'change':>8s}")
    for key in sorted(ref_cat):
        r, c = ref_cat[key], cand_cat.get(key, 0)
        change = (c - r) / r if r else 0.0
        flag = ""
        if c == 0:
            flag = "  MISSING"
        elif change < -args.max_drop:
            flag = "  REGRESSED"
        if flag:
            problems.append(f"{key}: {r} -> {c}{flag}")
        if flag or abs(change) > 0.02:
            print(f"{key:40s} {r:9d} {c:9d} {change:+8.1%}{flag}")

    print()
    for kind in sorted(ref_kind):
        r, c = ref_kind[kind], cand_kind.get(kind, 0)
        change = (c - r) / r if r else 0.0
        print(f"TOTAL {kind:30s} {r:9d} {c:9d} {change:+8.1%}")
        if c == 0 or change < -args.max_drop:
            problems.append(f"kind {kind}: {r} -> {c}")

    if problems:
        print("\nCOVERAGE FAILED:")
        for p in problems:
            print("  " + p)
        return 1
    print("\nCOVERAGE OK (no category dropped more than "
          f"{args.max_drop:.0%} and the total is {sum(cand_kind.values())} vs {sum(ref_kind.values())})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
