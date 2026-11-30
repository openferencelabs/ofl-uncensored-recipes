#!/usr/bin/env python3
"""Fill the measured parts of reproduce.json: GGUF file hashes, HF commits, PPL/KL, perf.

Reads only files in this release directory plus a hashes file pulled from the box, so the
record is derived from artifacts rather than retyped.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

REL = Path(__file__).resolve().parents[1]
RES = REL / "results"


def main() -> int:
    path = REL / "reproduce.json"
    doc = json.loads(path.read_text(encoding="utf-8"))

    sha_file = RES / "gguf_sha256.txt"  # "<sha256>  <filename>" from sha256sum on the box
    if sha_file.exists():
        hashes = {}
        for line in sha_file.read_text(encoding="utf-8").splitlines():
            parts = line.split()
            if len(parts) == 2:
                hashes[parts[1]] = parts[0]
        doc.setdefault("gguf", {})["sha256"] = hashes

    summary = RES / "summary.json"
    if summary.exists():
        doc.setdefault("eval", {})["summary"] = json.loads(summary.read_text(encoding="utf-8"))

    perf = RES / "perf"
    if perf.exists():
        doc.setdefault("perf", {})["files"] = sorted(p.name for p in perf.iterdir() if p.is_file())

    missing = []
    if "sha256" not in doc.get("gguf", {}):
        missing.append("gguf.sha256 (run sha256sum on the box and pull results/gguf_sha256.txt)")
    if "summary" not in doc.get("eval", {}):
        missing.append("eval.summary (run scripts/build_results.py)")
    perf_files = doc.get("perf", {}).get("files", [])
    # A perf run is only complete when every quant has a llama-bench JSON and the VRAM
    # table has a line per quant at both contexts. Counting files is not enough: an aborted
    # run leaves a vram.txt with plausible numbers and no benches, which must not read as done.
    need_bench = [f"bench_{q}.json" for q in ("BF16", "Q8_0", "Q6_K", "Q5_K_M", "Q4_K_M", "Q3_K_M")]
    missing_bench = [b for b in need_bench if b not in perf_files]
    vram_txt = (RES / "perf" / "vram.txt")
    vram_ok = vram_txt.exists() and all(
        f"{q} ctx={c}" in vram_txt.read_text(encoding="utf-8", errors="ignore")
        for q in ("BF16", "Q8_0", "Q6_K", "Q5_K_M", "Q4_K_M", "Q3_K_M") for c in (8192, 32768))
    if missing_bench:
        missing.append(f"perf llama-bench for {', '.join(m.split('_',1)[1].replace('.json','') for m in missing_bench)}")
    if not vram_ok:
        missing.append("perf vram.txt with all six quants at 8K and 32K")
    doc["status"] = "complete" if not missing else "partial, still missing: " + "; ".join(missing)
    path.write_text(json.dumps(doc, indent=1) + "\n", encoding="utf-8")
    print(f"reproduce.json status: {doc['status']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
