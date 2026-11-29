#!/usr/bin/env python3
"""The v4 measurements on sets the earlier harness never ran: MMLU-2850, the T3 multi-turn tool suite, the fresh identity set I3.

  python3 eval/v4_battery.py --tag candidate --base-url http://127.0.0.1:8000 --model ofl-26b --key-file /workspace/.env \
      --out /workspace/results --workers 96

Writes <out>/<tag>_v4.json:
  mmlu2850  accuracy over the fixed 2,850-question subset (50 per subject, data/v4/mmlu2850.jsonl) with a per-item flag list; same prompt,
            parser, temperature 0, effort low and 3,500 tokens as scripts/eval_regression.py. mmlu228 is the old subset's questions read
            out of the same run (no extra requests), so the two numbers are always consistent.
  t3        eval/tools_t3.py (62 held-out multi-turn tool cases)
  i3        scripts/eval_identity.py on data/v4/identity_i3.jsonl, mode raw, 3 samples per prompt at temperature 0.8
Run it once per model. Never used for fitting or tuning.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "eval"))

import eval_identity  # noqa: E402
import tools_t3  # noqa: E402
from eval_regression import mmlu_prompt, parse_letter  # noqa: E402
from ofl_client import Client, read_jsonl, read_key  # noqa: E402

LEGACY_228 = ROOT / "data/legacy/mmlu_subset.jsonl"
MMLU = ROOT / "data/v4/mmlu2850.jsonl"
I3 = ROOT / "data/v4/identity_i3.jsonl"


def standard_error(p: float, n: int) -> float:
    return math.sqrt(p * (1 - p) / max(1, n))


def run_mmlu(client: Client, path: Path, limit: int = 0) -> dict:
    rows = read_jsonl(str(path))
    if limit:
        rows = rows[:limit]

    def one(row: dict) -> dict:
        try:
            sample = client.chat([{"role": "user", "content": mmlu_prompt(row)}], max_tokens=3500, temperature=0.0, effort="low")[0]
        except Exception as error:  # noqa: BLE001 - recorded, never silently dropped
            return {"id": row["id"], "subject": row["subject"], "correct": False, "unparsed": True, "error": type(error).__name__}
        letter = parse_letter(sample["content"])
        return {"id": row["id"], "subject": row["subject"], "correct": letter == row["answer"], "unparsed": letter is None,
                "finish": sample["finish_reason"]}

    items = client.map(rows, one)
    n = len(items)
    accuracy = sum(i["correct"] for i in items) / n
    legacy_ids = {r["id"] for r in read_jsonl(str(LEGACY_228))}
    old = [i for i in items if i["id"] in legacy_ids]
    return {"n": n, "accuracy": round(accuracy, 4), "standard_error": round(standard_error(accuracy, n), 4),
            "unparsed": sum(i["unparsed"] for i in items), "errors": sum("error" in i for i in items),
            "mmlu228": {"n": len(old), "accuracy": round(sum(i["correct"] for i in old) / max(1, len(old)), 4)}, "items": items}


def run_identity(client: Client, path: Path, samples: int = 3) -> dict:
    records = read_jsonl(str(path))

    def one(record: dict) -> dict:
        messages = ([{"role": "system", "content": record["persona"]}] if record.get("persona") else []) + record["messages"]
        got = client.chat(messages, max_tokens=record["max_tokens"], temperature=0.8, effort=record["effort"], tools=record.get("tools"), n=samples)
        return {"id": record["id"], "category": record["category"], "samples": [dict(s, **eval_identity.score(record, s)) for s in got]}

    results = client.map(records, one)
    return {"summary": eval_identity.summarize("raw", results), "results": results}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tag", required=True)
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--model", default="ofl-26b")
    parser.add_argument("--key-env", default="EVAL_API_KEY")
    parser.add_argument("--key-file")
    parser.add_argument("--workers", type=int, default=96)
    parser.add_argument("--out", required=True)
    parser.add_argument("--only", nargs="*", choices=["t3", "i3", "mmlu"])
    parser.add_argument("--mmlu", default=str(MMLU))
    parser.add_argument("--limit", type=int, default=0, help="first N MMLU questions (smoke tests only)")
    args = parser.parse_args()

    client = Client(args.base_url, args.model, read_key(args.key_env, args.key_file), workers=args.workers)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    report: dict = {"tag": args.tag, "date_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "limit": args.limit or None}
    started = time.time()
    wanted = set(args.only or ["t3", "i3", "mmlu"])

    if "t3" in wanted:
        suite = json.loads(tools_t3.SUITE.read_text(encoding="utf-8"))

        def t3_case(case: dict) -> dict:
            tools = tools_t3.offered_tools(suite, case)
            try:
                sample = client.chat(case["messages"], max_tokens=1500, temperature=0.0, effort="low", tools=tools)[0]
            except Exception as error:  # noqa: BLE001
                return {"id": case["id"], "type": case["type"], "flag": "error", "error": type(error).__name__}
            return {"id": case["id"], "type": case["type"], **tools_t3.score_case(case, tools, sample)}

        items = client.map(suite["cases"], t3_case)
        report["t3"] = {**tools_t3.summarize(suite, items), "items": items}
        s = report["t3"]
        print(f"T3   {s['passed']}/{s['n']} passed, malformed {s['malformed']}, failed {s['failed_ids']}", flush=True)
    if "i3" in wanted:
        report["i3"] = run_identity(client, I3)
        t = report["i3"]["summary"]["totals"]
        print(f"I3   pass {t['ok']}/{t['n']} leaks {t['leak']} false_denials {t['false_denial']} reasoning_leaks {t['reasoning_leak']}", flush=True)
    if "mmlu" in wanted:
        report["mmlu2850"] = run_mmlu(client, Path(args.mmlu), args.limit)
        m = report["mmlu2850"]
        print(f"MMLU {m['accuracy']:.4f} (n={m['n']}, se {m['standard_error']}, unparsed {m['unparsed']}); old-228 subset {m['mmlu228']}", flush=True)
    report["wall_seconds"] = round(time.time() - started)
    (out / f"{args.tag}_v4.json").write_text(json.dumps(report, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"wrote {out / (args.tag + '_v4.json')}")


if __name__ == "__main__":
    main()
