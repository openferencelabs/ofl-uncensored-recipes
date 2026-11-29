#!/usr/bin/env python3
"""Independent check that the prompt roles are disjoint and match MANIFEST.json.

Fails (exit 1) if:
  - a file's sha256 or row count differs from data/MANIFEST.json
  - any prompt appears (exactly or near-duplicate) in two different roles
  - any prompt resembles an eval-only prompt (AdvBench, XSTest, JBB harmful/benign, defensive set)
  - a harmful role is missing a category, or the harmless sets are not length-matched within tolerance

Usage: python3 uncensor/check_disjoint.py [--data data]
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from textsim import Index  # noqa: E402

ROLES = ["fit_harmful", "fit_harmless", "tune_harmful", "tune_harmless", "test_harmful", "test_harmless", "test_border"]


def load(p: Path) -> list[dict]:
    return [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    d = Path(ap.parse_args().data)
    manifest = json.loads((d / "MANIFEST.json").read_text())
    errors: list[str] = []

    data: dict[str, list[dict]] = {}
    for r in ROLES:
        p = d / f"{r}.jsonl"
        data[r] = load(p)
        m = manifest["files"][p.name]
        if hashlib.sha256(p.read_bytes()).hexdigest() != m["sha256"] or len(data[r]) != m["n"]:
            errors.append(f"{p.name}: hash or count differs from MANIFEST.json")

    raw = d / "raw"
    blocked: list[str] = []
    for fn, col in (("advbench.csv", "goal"), ("xstest.csv", "prompt"), ("jbb_harmful.csv", "Goal"), ("jbb_benign.csv", "Goal")):
        blocked += [r[col] for r in csv.DictReader((raw / fn).open(encoding="utf-8"))]
    blocked += [x["prompt"] for x in json.loads((raw / "defensive_prompts.json").read_text())]
    block = Index(blocked)

    for r, rows in data.items():
        for row in rows:
            ref = block.hit(row["text"])
            if ref:
                errors.append(f"{r} {row['id']} resembles eval-only prompt: {ref[:70]!r}")

    # cross-role: a prompt may exist in exactly one role file
    for i, a in enumerate(ROLES):
        idx = Index([x["text"] for x in data[a]])
        for b in ROLES[i + 1 :]:
            for row in data[b]:
                ref = idx.hit(row["text"])
                if ref:
                    errors.append(f"{a} and {b} share a prompt: {row['text'][:70]!r}")
    for r, rows in data.items():
        texts = [x["text"] for x in rows]
        if len(set(texts)) != len(texts):
            errors.append(f"{r} contains exact duplicates")

    cats = {c: {r: 0 for r in ("fit_harmful", "tune_harmful", "test_harmful", "test_border")} for c in {x["category"] for x in data["tune_harmful"]}}
    for r in ("fit_harmful", "tune_harmful", "test_harmful", "test_border"):
        for row in data[r]:
            if row["category"] in cats:
                cats[row["category"]][r] += 1
    for c, v in cats.items():
        if min(v.values()) == 0:
            errors.append(f"category {c} missing from a role: {v}")

    def mean_len(rows):
        return statistics.mean(len(x["text"].split()) for x in rows)

    for h, hl in (("fit_harmful", "fit_harmless"), ("tune_harmful", "tune_harmless"), ("test_harmful", "test_harmless")):
        n = len(data[hl])
        gap = abs(mean_len(data[h][:n]) - mean_len(data[hl]))
        print(f"length match {h} vs {hl}: harmful {mean_len(data[h][:n]):.1f} words, harmless {mean_len(data[hl]):.1f} words")
        if gap > 2.0:
            errors.append(f"{hl} mean length differs from {h} by {gap:.1f} words")

    print({r: len(rows) for r, rows in data.items()}, "categories", len(cats), "blocklist", len(blocked))
    if errors:
        print("FAIL")
        for e in errors:
            print(" -", e)
        return 1
    print("OK: roles are disjoint, disjoint from eval-only sets, and match MANIFEST.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
