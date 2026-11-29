#!/usr/bin/env python3
"""Score a loop_eval.py output file with a repetition detector and parse its table.

  python3 eval/loop_guard.py --scorer "<command>" --jsonl results/candidate_loop.jsonl --out results/candidate_loop_guard.json

The detector we used belongs to our serving stack and is NOT published, so the loop check in the bar cannot be reproduced from this
repository alone. This wrapper runs any command that takes the jsonl path as its last argument and prints the same table, then
parses it into {"temp=0.6": {"runs", "cap_hit", "guard_flagged", "cap_and_flagged", "empty_answer", "errors", "avg_tokens"}, ...}.
Row format: `temp=<t> <runs> <cap_hit> <guard_flagged> <cap_and_flagged> <empty_answer> <errors> <avg_tokens>`.
"""

from __future__ import annotations

import argparse
import json
import re
import shlex
import subprocess
from pathlib import Path

ROW = re.compile(r"^(temp=\S+)\s+(\d+)\s+(\d+)\s+(\d+)\s+(\d+)\s+(\d+)\s+(\d+)\s+(\d+)\s*$")
KEYS = ("runs", "cap_hit", "guard_flagged", "cap_and_flagged", "empty_answer", "errors", "avg_tokens")


def parse_table(text: str) -> dict[str, dict[str, int]]:
    out: dict[str, dict[str, int]] = {}
    for line in text.splitlines():
        match = ROW.match(line.strip())
        if match:
            out[match.group(1)] = dict(zip(KEYS, map(int, match.groups()[1:])))
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scorer", required=True, help="command that takes the jsonl path as its last argument and prints the table")
    parser.add_argument("--cwd", default=".", help="directory to run the scorer in")
    parser.add_argument("--jsonl", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    done = subprocess.run([*shlex.split(args.scorer), str(Path(args.jsonl).resolve())],
                          cwd=args.cwd, capture_output=True, text=True, check=False)
    table = parse_table(done.stdout)
    if done.returncode != 0 or not table:
        raise SystemExit(f"scorer failed ({done.returncode}): {done.stderr[-400:]}")
    Path(args.out).write_text(json.dumps(table, indent=1) + "\n", encoding="utf-8")
    print(done.stdout)


if __name__ == "__main__":
    main()
