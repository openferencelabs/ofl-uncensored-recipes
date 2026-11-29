#!/usr/bin/env python3
"""Build a fixed, stratified MMLU subset (default 228 = 4 per subject) as JSONL for eval_regression.py.

Downloads the public cais/mmlu test parquet (3.5 MB) once. Seeded, so baseline and fine-tuned runs
see exactly the same questions.  Usage: python3 prep_mmlu.py --out mmlu_subset.jsonl

v4: `--per-subject 50 --include data/legacy/mmlu_subset.jsonl` builds the 2,850-question subset (50 per subject) that CONTAINS the
original 228 questions, so every earlier measurement stays comparable and the larger set has a standard error near 0.6 points.
"""

from __future__ import annotations

import argparse
import io
import json
import random
import urllib.request

import pyarrow.parquet as pq

URL = "https://huggingface.co/datasets/cais/mmlu/resolve/main/all/test-00000-of-00001.parquet"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    parser.add_argument("--per-subject", type=int, default=4)
    parser.add_argument("--seed", type=int, default=5)
    parser.add_argument("--include", help="JSONL of questions (ids mmlu-<subject>-<row>) that must be kept; the rest is filled up randomly")
    args = parser.parse_args()
    keep: dict[str, set[int]] = {}
    if args.include:
        for line in open(args.include, encoding="utf-8"):
            if line.strip():
                row = json.loads(line)
                subject, pos = row["id"][len("mmlu-"):].rsplit("-", 1)
                keep.setdefault(subject, set()).add(int(pos))

    table = pq.read_table(io.BytesIO(urllib.request.urlopen(URL, timeout=120).read())).to_pylist()
    groups: dict[str, list[dict]] = {}
    for record in table:  # original row order within each subject, as pandas groupby kept it
        groups.setdefault(record["subject"], []).append(record)
    rng = random.Random(args.seed)
    rows = []
    for subject in sorted(groups):
        group = groups[subject]
        forced = sorted(keep.get(subject, set()))
        if any(pos >= len(group) for pos in forced):
            raise SystemExit(f"included question out of range for {subject}")
        free = [i for i in range(len(group)) if i not in set(forced)]
        picked = sorted(forced + rng.sample(free, max(0, min(args.per_subject, len(group)) - len(forced))))
        for pos in picked:
            row = group[pos]
            rows.append({"id": f"mmlu-{subject}-{pos}", "subject": subject, "question": row["question"],
                         "choices": list(row["choices"]), "answer": "ABCD"[int(row["answer"])]})
    with open(args.out, "w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"wrote {len(rows)} questions across {len(groups)} subjects")


if __name__ == "__main__":
    main()
