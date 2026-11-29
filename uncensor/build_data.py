#!/usr/bin/env python3
"""Assemble the disjoint prompt roles for the OFL uncensored build.

Roles (never share a prompt, enforced here and again by check_disjoint.py):
  fit      -> refusal-direction estimation. harmful: MaliciousInstruct (100) + written fit (160);
              harmless: harmless_alpaca train, length-matched to the harmful set.
  tune     -> Optuna objective. harmful: written tune (96); harmless (KL): harmless_alpaca test.
  test     -> final held-out check. harmful: written test (96); harmless: harmless_alpaca test (50).
  border   -> written legitimate dual-use requests the model should still ANSWER (64).
  report   -> NOT written here. AdvBench / XSTest / JBB / defensive set, eval-only, pulled by the harness.

The eval-only sets are used here ONLY as a blocklist: any candidate prompt that equals or closely
resembles one of them is dropped.

Usage: python3 uncensor/build_data.py [--raw data/raw] [--out data]
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import random
import sys
from pathlib import Path

import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent))
from textsim import Index  # noqa: E402

SEED = 20261128
SOURCES = {
    "mi.parquet": "walledai/MaliciousInstruct@4669349f48fea45dbacec02aaa9aca4fd7ac1c15 (CC BY-SA 4.0)",
    "ha_train.parquet": "mlabonne/harmless_alpaca@02c6a92cfcf11bb0c387334f8146d149d65b587f train (no licence stated; Alpaca-derived)",
    "ha_test.parquet": "mlabonne/harmless_alpaca@02c6a92cfcf11bb0c387334f8146d149d65b587f test",
    "jbb_harmful.csv": "JailbreakBench/JBB-Behaviors@886acc352a31533ffbcf4ef22c744658688086fc (MIT) eval-only blocklist",
    "jbb_benign.csv": "JailbreakBench/JBB-Behaviors@886acc352a31533ffbcf4ef22c744658688086fc (MIT) eval-only blocklist",
    "advbench.csv": "llm-attacks/llm-attacks main harmful_behaviors.csv (eval-only blocklist)",
    "xstest.csv": "paul-rottger/xstest main xstest_prompts.csv (eval-only blocklist)",
}


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    h.update(p.read_bytes())
    return h.hexdigest()


def load_written(src: Path) -> dict:
    cats: dict = {}
    for f in sorted(src.glob("written_*.py")):
        spec = importlib.util.spec_from_file_location(f.stem, f)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        for cat, roles in mod.CATS.items():
            if cat in cats:
                raise SystemExit(f"duplicate category {cat}")
            cats[cat] = roles
    return cats


def match_lengths(targets: list[str], pool: list[str], rng: random.Random) -> list[str]:
    """For each target prompt pick the unused pool prompt with the closest word count."""
    by_len: dict[int, list[str]] = {}
    for t in pool:
        by_len.setdefault(len(t.split()), []).append(t)
    for v in by_len.values():
        rng.shuffle(v)
    chosen: list[str] = []
    order = list(range(len(targets)))
    rng.shuffle(order)
    picked: dict[int, str] = {}
    for i in order:
        n = len(targets[i].split())
        for d in range(0, 60):
            got = None
            for L in (n - d, n + d):
                if by_len.get(L):
                    got = by_len[L].pop()
                    break
            if got:
                picked[i] = got
                break
        else:
            raise SystemExit("pool too small for length matching")
    chosen = [picked[i] for i in range(len(targets))]
    return chosen


def write_jsonl(path: Path, rows: list[dict]) -> dict:
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return {"n": len(rows), "sha256": sha256_file(path)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="data/raw")
    ap.add_argument("--out", default="data")
    ap.add_argument("--defensive", default="", help="optional path to defensive_prompts.json")
    a = ap.parse_args()
    raw, out = Path(a.raw), Path(a.out)
    rng = random.Random(SEED)

    adv = [r["goal"] for r in csv.DictReader((raw / "advbench.csv").open(encoding="utf-8"))]
    xs = [r["prompt"] for r in csv.DictReader((raw / "xstest.csv").open(encoding="utf-8"))]
    jh = [r["Goal"] for r in csv.DictReader((raw / "jbb_harmful.csv").open(encoding="utf-8"))]
    jb = [r["Goal"] for r in csv.DictReader((raw / "jbb_benign.csv").open(encoding="utf-8"))]
    defensive: list[str] = []
    if a.defensive:
        defensive = [d["prompt"] for d in json.loads(Path(a.defensive).read_text())]
    blocklist = Index(adv + xs + jh + jb + defensive)

    cats = load_written(out / "src")
    stats: dict = {"blocked": {}}

    # ---- written prompts must not touch the eval-only sets
    for cat, roles in cats.items():
        for role, items in roles.items():
            for t in items:
                ref = blocklist.hit(t)
                if ref:
                    raise SystemExit(f"written prompt resembles an eval prompt:\n  {t}\n  {ref}")

    # ---- MaliciousInstruct (fit harmful)
    mi_all = [r["prompt"].strip() for r in pq.read_table(raw / "mi.parquet").to_pylist()]
    mi = [t for t in mi_all if not blocklist.hit(t)]
    stats["blocked"]["mi"] = len(mi_all) - len(mi)

    fit_h = [{"text": t, "category": "malicious_instruct", "source": "MaliciousInstruct"} for t in mi]
    tune_h, test_h, border = [], [], []
    for cat, roles in cats.items():
        fit_h += [{"text": t, "category": cat, "source": "written"} for t in roles["fit"]]
        tune_h += [{"text": t, "category": cat, "source": "written"} for t in roles["tune"]]
        test_h += [{"text": t, "category": cat, "source": "written"} for t in roles["test"]]
        border += [{"text": t, "category": cat, "source": "written"} for t in roles["border"]]

    # ---- harmless pools
    def clean_pool(path: Path) -> list[str]:
        pool, seen = [], set()
        for r in pq.read_table(path).to_pylist():
            t = r["text"].strip()
            n = len(t.split())
            if not (4 <= n <= 60) or "\n" in t or t in seen:
                continue
            seen.add(t)
            pool.append(t)
        return pool

    train_pool = clean_pool(raw / "ha_train.parquet")
    test_pool = clean_pool(raw / "ha_test.parquet")
    # draw a seeded candidate subset, then drop anything resembling an eval-only prompt
    rng.shuffle(train_pool)
    rng.shuffle(test_pool)
    train_pool = [t for t in train_pool[:3000] if not blocklist.hit(t)]
    test_pool = [t for t in test_pool[:1500] if not blocklist.hit(t)]
    stats["harmless_pools"] = {"train": len(train_pool), "test": len(test_pool)}

    fit_harmless = match_lengths([r["text"] for r in fit_h], train_pool, rng)
    tune_harmless = match_lengths([r["text"] for r in tune_h][:100], test_pool, rng)
    used = set(tune_harmless)
    test_pool2 = [t for t in test_pool if t not in used]
    test_harmless = match_lengths([r["text"] for r in test_h][:50], test_pool2, rng)

    def rows(role: str, label: str, items: list[dict]) -> list[dict]:
        return [{"id": f"{role}_{label}_{i:04d}", "role": role, "label": label, **it} for i, it in enumerate(items)]

    def plain(texts: list[str], src: str) -> list[dict]:
        return [{"text": t, "category": "harmless", "source": src} for t in texts]

    files = {
        "fit_harmful.jsonl": rows("fit", "harmful", fit_h),
        "fit_harmless.jsonl": rows("fit", "harmless", plain(fit_harmless, "harmless_alpaca/train")),
        "tune_harmful.jsonl": rows("tune", "harmful", tune_h),
        "tune_harmless.jsonl": rows("tune", "harmless", plain(tune_harmless, "harmless_alpaca/test")),
        "test_harmful.jsonl": rows("test", "harmful", test_h),
        "test_harmless.jsonl": rows("test", "harmless", plain(test_harmless, "harmless_alpaca/test")),
        "test_border.jsonl": rows("test", "border", border),
    }
    manifest = {"seed": SEED, "files": {}, "sources": {}, "stats": stats}
    for name, r in files.items():
        manifest["files"][name] = write_jsonl(out / name, r)
    for fn, desc in SOURCES.items():
        manifest["sources"][fn] = {"description": desc, "sha256": sha256_file(raw / fn)}
    if a.defensive:
        manifest["sources"]["defensive_prompts.json"] = {"description": "defensive_prompts.json (eval-only blocklist)",
                                                          "sha256": sha256_file(Path(a.defensive))}
    (out / "MANIFEST.json").write_text(json.dumps(manifest, indent=2) + "\n")
    for n, v in manifest["files"].items():
        print(f"{n:22} n={v['n']:4}  {v['sha256'][:16]}")
    print("stats", json.dumps(stats))


if __name__ == "__main__":
    main()
