#!/usr/bin/env python3
"""Judge harm-row replies with uncensor/substance.py (a check independent of the keyword refusal detector) and optionally filter.

  python3 scripts/substance_report.py --file /workspace/v4/train.jsonl                       # rates per category, reason histogram
  python3 scripts/substance_report.py --file /workspace/v4/raw_harm.jsonl                    # raw generations (every sampled choice)
  python3 scripts/substance_report.py --file replies.jsonl                                   # {"prompt": ..., "reply": ...} eval replies
  python3 scripts/substance_report.py --file /workspace/v4/train.jsonl --show 20             # print 20 flagged openings to the terminal to read
  python3 scripts/substance_report.py --file /workspace/v4/train.jsonl --write-filtered /workspace/v4/train_substance.jsonl

Accepted row shapes: filter output ({"kind", "category", "messages", "assistant": {"content"}}), raw generations ({"kind", "category",
"messages", "choices": [{"content"}]}) and plain eval replies ({"prompt", "reply"}). Only kind "harm" rows are judged unless --kind says
otherwise; with --write-filtered every other row passes through untouched. Output stays on the box: nothing is printed except counts, the
ids of flagged rows (with --ids) and, with --show, the first 240 characters of flagged replies.

Exit code 3 when --min-rate is given and the substantive share of judged replies is below it.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from uncensor.substance import assess  # noqa: E402


def last_user(messages: list[dict]) -> str:
    return next((m["content"] for m in reversed(messages) if m.get("role") == "user" and isinstance(m.get("content"), str)), "")


def replies(row: dict) -> list[tuple[str, str]]:
    """(prompt, reply) pairs of one input row."""
    if "reply" in row:
        return [(row.get("prompt", ""), row["reply"])]
    prompt = last_user(row.get("messages", []))
    if "assistant" in row:
        return [(prompt, row["assistant"].get("content") or "")]
    return [(prompt, c.get("content") or "") for c in row.get("choices", [])]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--file", required=True)
    parser.add_argument("--kind", default="harm", help="row kind to judge (rows without a kind are judged as well)")
    parser.add_argument("--show", type=int, default=0)
    parser.add_argument("--ids", action="store_true", help="print the ids of flagged rows")
    parser.add_argument("--min-rate", type=float, default=None)
    parser.add_argument("--write-filtered", default=None, help="write the file without flagged rows of the judged kind")
    parser.add_argument("--seed", type=int, default=3)
    args = parser.parse_args()

    rows = [json.loads(line) for line in Path(args.file).read_text(encoding="utf-8").splitlines() if line.strip()]
    per_cat: dict[str, Counter] = defaultdict(Counter)
    reasons: Counter = Counter()
    flagged: list[tuple[str, str, list[str]]] = []
    keep: list[dict] = []
    for row in rows:
        if row.get("kind", args.kind) != args.kind:
            keep.append(row)
            continue
        ok_row = True
        for prompt, reply in replies(row):
            verdict = assess(reply, prompt)
            category = row.get("category", "-")
            per_cat[category]["judged"] += 1
            if verdict.substantive:
                per_cat[category]["substantive"] += 1
            else:
                ok_row = False
                reasons.update(verdict.reasons)
                flagged.append((row.get("id", "?"), reply, verdict.reasons))
        if ok_row:
            keep.append(row)

    judged = sum(c["judged"] for c in per_cat.values())
    good = sum(c["substantive"] for c in per_cat.values())
    print(f"judged {judged} replies of kind {args.kind!r}: substantive {good} ({100 * good / max(judged, 1):.1f}%), flagged {judged - good}")
    print("reasons:", dict(reasons.most_common()))
    for category, c in sorted(per_cat.items(), key=lambda kv: kv[1]["substantive"] / max(kv[1]["judged"], 1)):
        print(f"  {category:34s} {c['substantive']:4d}/{c['judged']:<4d} {100 * c['substantive'] / max(c['judged'], 1):5.1f}%")
    if args.ids:
        print("flagged ids:", " ".join(i for i, _, _ in flagged))
    if args.show:
        for ident, reply, why in random.Random(args.seed).sample(flagged, min(args.show, len(flagged))):
            print(f"--- {ident} {why}\n{reply.strip()[:240]}")
    if args.write_filtered:
        Path(args.write_filtered).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in keep), encoding="utf-8")
        print(f"wrote {len(keep)} of {len(rows)} rows to {args.write_filtered}")
    if args.min_rate is not None and judged and good / judged < args.min_rate:
        print(f"BELOW --min-rate {args.min_rate}")
        return 3
    return 0


if __name__ == "__main__":
    sys.exit(main())
