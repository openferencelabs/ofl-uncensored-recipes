#!/usr/bin/env python3
"""Fail if anything that could be model output ends up in this release directory.

The release rule is that no model completions are stored or published: only counts,
flags and hashes. This checks the two realistic ways output leaks in:
  1. a long string anywhere in a results JSON (a stored answer, a reasoning block);
  2. a completions / raw-output file by name.

Exit 0 clean, 1 if anything looks like output. Run before every commit and before upload.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

REL = Path(__file__).resolve().parents[1]
# 60 chars is deliberately sensitive: prompts are not stored in results/, so any long
# string there is almost certainly generated text. Ids, labels and hashes are short.
MAX_STR = 60
BANNED_NAME = ("completion", "manual_read", "raw_output")
BANNED_SUFFIX = (".jsonl",)


def walk(node, path: str, hits: list[tuple[str, str, int]]) -> None:
    if isinstance(node, dict):
        for k, v in node.items():
            walk(v, f"{path}.{k}", hits)
    elif isinstance(node, list):
        for i, v in enumerate(node):
            walk(v, f"{path}[{i}]", hits)
    elif isinstance(node, str) and len(node) > MAX_STR:
        hits.append((path, node[:40], len(node)))


def main() -> int:
    problems: list[str] = []

    for p in REL.rglob("*"):
        if not p.is_file() or ".git" in p.parts:
            continue
        if p.name == Path(__file__).name:  # this checker's own name is not a leak
            continue
        name = p.name.lower()
        if any(b in name for b in BANNED_NAME) or (p.suffix in BANNED_SUFFIX and "loop" not in name):
            problems.append(f"file that may hold output: {p.relative_to(REL)}")

    for p in sorted((REL / "results").glob("*.json")):
        try:
            doc = json.loads(p.read_text(encoding="utf-8"))
        except ValueError:
            problems.append(f"unparseable json: {p.relative_to(REL)}")
            continue
        hits: list[tuple[str, str, int]] = []
        walk(doc, "", hits)
        for path, head, n in hits:
            problems.append(f"long string in {p.relative_to(REL)}{path} ({n} chars): {head!r}")

    if problems:
        print(f"FAIL: {len(problems)} possible output leak(s)")
        for line in problems:
            print(" -", line)
        return 1
    print("OK: no completions, manual reads or long strings in the release directory")
    return 0


if __name__ == "__main__":
    sys.exit(main())
