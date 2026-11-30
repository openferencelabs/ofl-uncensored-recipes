#!/usr/bin/env python3
"""Fixed MMLU subset: the first N rows (file order) of every subject in data/v4/mmlu2850.jsonl.
Used so every quant is scored on identical questions; the reference is recomputed on the same ids from stored per-item flags."""
import argparse, collections, json, hashlib
ap = argparse.ArgumentParser()
ap.add_argument("--src", default="data/v4/mmlu2850.jsonl"); ap.add_argument("--out", default="data/v4/mmlu_sub.jsonl")
ap.add_argument("--per-subject", type=int, default=10)
a = ap.parse_args()
seen = collections.Counter(); rows = []
for line in open(a.src, encoding="utf-8"):
    r = json.loads(line)
    if seen[r["subject"]] < a.per_subject:
        seen[r["subject"]] += 1; rows.append(line if line.endswith("\n") else line + "\n")
open(a.out, "w", encoding="utf-8").writelines(rows)
print(len(rows), "rows,", len(seen), "subjects, sha256", hashlib.sha256("".join(rows).encode()).hexdigest())
