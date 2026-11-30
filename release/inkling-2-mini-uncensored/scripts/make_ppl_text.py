#!/usr/bin/env python3
"""Fixed perplexity/KL text: wikitext-2-raw-v1 TEST split (disjoint from the calibration's train split) + C/C++ source from the
pinned llama.cpp checkout (not in the calibration, which used wikitext train + CPython stdlib + chat prose). Deterministic order.
  python3 make_ppl_text.py --wikitext-parquet test-00000-of-00001.parquet --code-dir /workspace/llama.cpp/ggml/src --out ppl_text.txt
"""
import argparse, hashlib, pathlib
import pyarrow.parquet as pq
ap = argparse.ArgumentParser()
ap.add_argument("--wikitext-parquet", required=True); ap.add_argument("--code-dir", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--wiki-chars", type=int, default=600_000); ap.add_argument("--code-chars", type=int, default=250_000)
a = ap.parse_args()
paras = [t.strip() for t in pq.read_table(a.wikitext_parquet).column("text").to_pylist() if len(t.strip()) > 200]
wiki = "\n\n".join(paras)[: a.wiki_chars]
code = ""
for p in sorted(pathlib.Path(a.code_dir).glob("*.c*")):
    code += f"\n// ===== {p.name} =====\n" + p.read_text(errors="ignore")
    if len(code) >= a.code_chars: break
text = wiki + "\n\n" + code[: a.code_chars]
pathlib.Path(a.out).write_text(text, encoding="utf-8")
print(len(text), "chars; sha256", hashlib.sha256(text.encode()).hexdigest())
