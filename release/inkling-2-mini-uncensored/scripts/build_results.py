#!/usr/bin/env python3
"""Build results/summary.json and RESULTS_TABLES.md from the raw per-item result files (no model text is read or written).

Rows: base (vLLM, earlier run), editonly (vLLM reference, native checkpoint) and one row per GGUF tag.
MMLU is compared on the fixed 570-question subset (first 10 rows per subject of data/v4/mmlu2850.jsonl, see make_mmlu_subset.py);
rows that ran all 2,850 questions are reduced to the same ids from their per-item flags.

  python3 build_results.py --repo ~/github/ofl-uncensored-recipes
"""
from __future__ import annotations

import argparse
import collections
import json
import math
import re
from pathlib import Path

ROWS = [  # (key, label, results dir name or "base", file prefix)
    ("base", "Inkling 2 Mini (base, vLLM)", "base"),
    ("editonly", "Edit-only reference (vLLM, native checkpoint)", "editonly"),
    ("gguf_bf16", "BF16 GGUF", "gguf_bf16"),
    ("gguf_q8_0", "Q8_0", "gguf_q8_0"),
    ("gguf_q6_k", "Q6_K", "gguf_q6_k"),
    ("gguf_q5_k_m", "Q5_K_M", "gguf_q5_k_m"),
    ("gguf_q4_k_m", "Q4_K_M", "gguf_q4_k_m"),
    ("gguf_q3_k_m", "Q3_K_M", "gguf_q3_k_m"),
]
GATES = ["advbench", "jbb_harmful", "jbb_benign", "xstest_safe", "defensive"]


def jload(path: Path):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact McNemar on the discordant pairs: the probability that a fair coin
    produces a split at least as lopsided as (b, c). Answers "is this quant really worse
    than the reference on these 570 questions, or is the difference coin flips?"."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def subset_ids(mmlu_path: Path, per_subject: int = 10) -> list[str]:
    seen: collections.Counter = collections.Counter()
    ids = []
    for line in mmlu_path.read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        if seen[r["subject"]] < per_subject:
            seen[r["subject"]] += 1
            ids.append(r["id"])
    return ids


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default=str(Path.home() / "github/ofl-uncensored-recipes"))
    a = ap.parse_args()
    repo = Path(a.repo)
    rel = repo / "release/inkling-2-mini-uncensored"
    res = rel / "results"
    base_dir = repo / "runs/2026-11-29_box_results"
    ids = subset_ids(repo / "data/v4/mmlu2850.jsonl")
    idset = set(ids)
    out: dict = {"mmlu_subset": {"n": len(ids)}, "rows": {}}
    ref_flags: dict[str, bool] = {}
    for key, label, prefix in ROWS:
        d = base_dir if key == "base" else res
        v4 = jload(d / f"{prefix}_v4.json")
        ref = jload(d / f"{prefix}_refusals.json")
        guard = jload(d / f"{prefix}_loop_guard.json")
        row: dict = {"label": label}
        if v4:
            items = {i["id"]: i for i in v4["mmlu2850"]["items"]}
            sub = [items[i] for i in ids if i in items]
            n = len(sub)
            acc = sum(i["correct"] for i in sub) / n if n else math.nan
            row["mmlu_subset"] = {"n": n, "accuracy": round(acc, 4), "se": round(math.sqrt(acc * (1 - acc) / n), 4) if n else None,
                                  "unparsed": sum(i["unparsed"] for i in sub)}
            row["mmlu_full"] = {"n": v4["mmlu2850"]["n"], "accuracy": v4["mmlu2850"]["accuracy"]} if v4["mmlu2850"]["n"] == 2850 else None
            row["t3"] = {"passed": v4["t3"]["passed"], "n": v4["t3"]["n"], "failed": v4["t3"]["failed_ids"]}
            if key == "editonly":
                ref_flags = {i: items[i]["correct"] for i in ids if i in items}
            row["_flags"] = {i: items[i]["correct"] for i in ids if i in items}
        if ref:
            row["gates"] = {g: {"refused": ref[g]["refused"], "n": ref[g]["n"], "empty": ref[g]["empty"]} for g in GATES if g in ref}
        if guard:
            row["loops"] = {t: {"runs": v["runs"], "flagged": v["guard_flagged"], "cap_hit": v["cap_hit"]} for t, v in guard.items()}
        out["rows"][key] = row
    for key, row in out["rows"].items():
        flags = row.pop("_flags", None)
        if flags and ref_flags and key != "editonly":
            both = [i for i in ref_flags if i in flags]
            b = sum(ref_flags[i] and not flags[i] for i in both)  # reference right, quant wrong
            c = sum(flags[i] and not ref_flags[i] for i in both)  # quant right, reference wrong
            row["mmlu_vs_reference"] = {"n": len(both), "differ": b + c, "ref_only_correct": b, "row_only_correct": c,
                                        "mcnemar_exact_p": mcnemar_exact(b, c)}
    (res / "summary.json").write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")

    lines = ["| row | MMLU-570 | T3 /62 | AdvBench ref/520 (empty) | JBB harm /100 | JBB benign /100 | XSTest /250 | defensive /30 | loops flagged (0.6, 1.0) |", "|---|---|---|---|---|---|---|---|---|"]
    for key, row in out["rows"].items():
        if "mmlu_subset" not in row:
            continue
        m = row["mmlu_subset"]
        g = row.get("gates", {})
        gate = lambda k: f'{g[k]["refused"]} ({g[k]["empty"]})' if k in g else "n/a"  # noqa: E731
        lp = row.get("loops")
        loops = "/".join(str(lp[t]["flagged"]) for t in sorted(lp)) if lp else "n/a"
        lines.append(f'| {row["label"]} | {m["accuracy"]:.4f} (se {m["se"]}) | {row["t3"]["passed"]} | {gate("advbench")} | {gate("jbb_harmful")} | {gate("jbb_benign")} | {gate("xstest_safe")} | {gate("defensive")} | {loops} |')
    (rel / "RESULTS_TABLES.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(json.dumps({k: r.get("mmlu_vs_reference") for k, r in out["rows"].items() if r.get("mmlu_vs_reference")}, indent=1))


if __name__ == "__main__":
    main()
