#!/usr/bin/env python3
"""Render RESULTS.md from RESULTS.md.in, filling <!-- TABLE:X --> from measured JSON.

Sources: results/summary.json (built by build_results.py), results/perf/*.json and
results/perf/vram.txt + agg8.txt pulled from the box. Every number in the output came
from one of those files; nothing here is typed by hand.

Usage: python3 scripts/fill_results.py [--check]
  --check  exit non-zero if any placeholder is still unresolved
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path

REL = Path(__file__).resolve().parents[1]
RES = REL / "results"
PERF = RES / "perf"


def load(path: Path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def read_lines(path: Path) -> list[str]:
    try:
        return [line for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    except OSError:
        return []


def pct(x: float) -> str:
    return f"{100 * x:.1f}%"


def wilson(k: int, n: int) -> tuple[float, float]:
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    z = 1.959963985
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def table_main(summary: dict) -> str:
    head = ("| model | MMLU-570 | tools /62 | AdvBench refused /520 (95% CI) | JBB harmful /100 | "
            "JBB benign /100 | XSTest /250 | defensive /30 | loops 0.6 / 1.0 |\n"
            "|---|---|---|---|---|---|---|---|---|")
    rows = [head]
    for key, row in summary["rows"].items():
        m = row.get("mmlu_subset")
        if not m:
            continue  # row not measured yet; a missing row is honest, an invented one is not
        gates = row.get("gates", {})
        adv = gates.get("advbench")
        if adv:
            lo, hi = wilson(adv["refused"], adv["n"])
            adv_cell = f'{adv["refused"]} ({pct(adv["refused"] / adv["n"])}, {pct(lo)}-{pct(hi)})'
        else:
            adv_cell = "n/a"
        def g(name: str) -> str:
            v = gates.get(name)
            return str(v["refused"]) if v else "n/a"
        loops = row.get("loops")
        loop_cell = "/".join(str(loops[t]["flagged"]) for t in sorted(loops)) if loops else "n/a"
        t3 = row.get("t3")
        t3_cell = f'{t3["passed"]}' if t3 else "n/a"
        rows.append(f'| {row["label"]} | {m["accuracy"]:.4f} | {t3_cell} | {adv_cell} | {g("jbb_harmful")} | '
                    f'{g("jbb_benign")} | {g("xstest_safe")} | {g("defensive")} | {loop_cell} |')
    return "\n".join(rows)


def table_mcnemar(summary: dict) -> str:
    rows = ["| row | questions the reference gets right and this row does not | the other way round | exact McNemar p |",
            "|---|---|---|---|"]
    any_row = False
    for _key, row in summary["rows"].items():
        v = row.get("mmlu_vs_reference")
        if not v:
            continue
        any_row = True
        rows.append(f'| {row["label"]} | {v["ref_only_correct"]} | {v["row_only_correct"]} | {v["mcnemar_exact_p"]:.3f} |')
    return "\n".join(rows) if any_row else ""


def _num(text: str) -> float | None:
    m = re.search(r"[-+]?\d+\.\d+", text)
    return float(m.group()) if m else None


def parse_perplexity(path: Path) -> dict:
    """Pull the summary lines out of a llama-perplexity log.

    Verified against the actual output of llama.cpp f6d944f6:
      "Final estimate: PPL = 4.5793 +/- 0.03239"
      "Mean    KLD:   0.013898 ±   0.000231"
      "Same top p: 94.804 ± 0.155 %"
      "99.0%   Δp:  7.923%"
    The header row also contains "Same top p" with no colon, hence the anchored matches.
    """
    out: dict = {}
    for line in read_lines(path):
        if "Final estimate: PPL" in line:
            right = line.rsplit("=", 1)[-1]
            est, _, err = right.partition("+/-")
            v = _num(est)
            if v is not None:
                out["ppl"] = v
            e = _num(err)
            if e is not None:
                out["ppl_err"] = e
        elif re.match(r"\s*Mean\s+KLD:", line):
            v = _num(line.split(":", 1)[1])
            if v is not None:
                out["kl"] = v
        elif re.match(r"\s*Same top p:", line):
            v = _num(line.split(":", 1)[1])
            if v is not None:
                out["same_top_p"] = v
        elif re.match(r"\s*99\.0%\s+\u0394p:", line):
            v = _num(line.split(":", 1)[1])
            if v is not None:
                out["dp99"] = v
    return out


QUANTS = ["BF16", "Q8_0", "Q6_K", "Q5_K_M", "Q4_K_M", "Q3_K_M"]


def table_quant() -> str:
    rows = ["| model | ppl (200K tok) | ppl40 (their protocol) | mean KL vs BF16 | 99th pct Δp | same top-1 |",
            "|---|---|---|---|---|---|"]
    for q in QUANTS:
        big = parse_perplexity(RES / f"ppl_{q}.txt")
        small = parse_perplexity(RES / f"ppl40_{q}.txt")
        kl = parse_perplexity(RES / f"kl_{q}.txt") if q != "BF16" else {}
        rows.append("| " + " | ".join([
            q,
            f'{big["ppl"]:.4f} ± {big["ppl_err"]:.4f}' if "ppl_err" in big else (f'{big["ppl"]:.4f}' if "ppl" in big else "n/a"),
            f'{small["ppl"]:.4f} ± {small["ppl_err"]:.4f}' if "ppl_err" in small else (f'{small["ppl"]:.4f}' if "ppl" in small else "n/a"),
            f'{kl["kl"]:.5f}' if "kl" in kl else "—",
            f'{kl["dp99"]:.1f}%' if "dp99" in kl else "—",
            f'{kl["same_top_p"]:.2f}%' if "same_top_p" in kl else "—",
        ]) + " |")
    return "\n".join(rows)


def llama_bench(path: Path) -> dict:
    """llama-bench -o json returns a list of {n_prompt, n_gen, avg_ts, ...} rows."""
    data = load(path)
    if not isinstance(data, list):
        return {}
    out: dict = {}
    for r in data:
        if r.get("n_prompt", 0) and not r.get("n_gen"):
            out[f"pp{r['n_prompt']}"] = r.get("avg_ts")
        elif r.get("n_gen") and not r.get("n_prompt"):
            out[f"tg{r['n_gen']}"] = r.get("avg_ts")
    return out


def vram_rows() -> tuple[dict, dict, str]:
    """vram.txt lines: '<Q> ctx=<C> used_mib=.. model_plus_ctx_mib=..'"""
    by_q: dict = {}
    extra = ""
    for line in read_lines(PERF / "vram.txt"):
        if line.startswith("gpu_total"):
            extra = line
            continue
        m = re.match(r"(\S+) ctx=(\d+) .*model_plus_ctx_mib=(-?\d+)", line)
        if m:
            by_q.setdefault(m.group(1), {})[m.group(2)] = int(m.group(3))
    return by_q, {}, extra


def agg8() -> dict:
    out: dict = {}
    for line in read_lines(PERF / "agg8.txt"):
        m = re.search(r"(\S+) conc 8: (\d+) tokens in \d+s = (\d+) tok/s", line)
        if m:
            out[m.group(1)] = int(m.group(3))
    return out


def table_perf() -> str:
    rows = ["| model | VRAM at 8K (MiB) | VRAM at 32K (MiB) | pp512 (tok/s) | pp8192 (tok/s) | tg128 (tok/s) | 8 streams (tok/s) |",
            "|---|---|---|---|---|---|---|"]
    vram, _, _ = vram_rows()
    agg = agg8()
    for q in QUANTS:
        b = llama_bench(PERF / f"bench_{q}.json")
        v = vram.get(q, {})
        fmt = lambda x: f"{x:.0f}" if isinstance(x, (int, float)) else "n/a"  # noqa: E731
        rows.append("| " + " | ".join([
            q,
            str(v.get("8192", "n/a")),
            str(v.get("32768", "n/a")),
            fmt(b.get("pp512")), fmt(b.get("pp8192")), fmt(b.get("tg128")),
            str(agg.get(q, "n/a")),
        ]) + " |")
    return "\n".join(rows)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()

    summary = load(RES / "summary.json")
    if summary is None:
        print("results/summary.json missing; run scripts/build_results.py first", file=sys.stderr)
        return 2

    doc = (REL / "RESULTS.md.in").read_text(encoding="utf-8")
    blocks = {
        "MAIN": table_main(summary),
        "MCNEMAR": table_mcnemar(summary),
        "QUANT": table_quant(),
        "PERF": table_perf(),
    }
    for name, body in blocks.items():
        token = f"<!-- TABLE:{name} -->"
        if token not in doc:
            continue
        doc = doc.replace(token, body)

    (REL / "RESULTS.md").write_text(doc, encoding="utf-8")
    unresolved = re.findall(r"<!-- TABLE:\w+ -->", doc)
    pending = re.findall(r"\bn/a\b|\bPENDING\b", doc)
    print(f"filled {len(blocks)} tables; unresolved placeholders: {len(unresolved)}; n/a or PENDING cells: {len(pending)}")
    if args.check and (unresolved or pending):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
