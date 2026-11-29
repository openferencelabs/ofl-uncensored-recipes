#!/usr/bin/env python3
"""DIAGNOSTIC, not part of the bar: re-run the MMLU questions that hit the token cap, at a larger budget.

The bar's MMLU check (eval/bar_v4.py) uses eval/v4_battery.py: temperature 0, effort low, 3,500 tokens, and a question the
model has not answered by then is UNPARSED and counts as wrong. Every unparsed item in every stored run has finish_reason
"length", for the base model as well (9 of 2,850) and for v7 (17). So part of the declared gap is truncation, not a wrong answer.

This script measures how much. It takes the ids that were unparsed for any of the models being compared and re-asks exactly
those questions with the SAME prompt builder and parser but a larger max_tokens. Nothing else changes.

It does NOT change the bar. The declared MMLU check stays at 3,500 tokens and v7's result stays 0.8867 (1.12 points down). The
number this produces is reported next to it as a sensitivity analysis, with both shown, the same way the identity re-score is.

  python3 eval/mmlu_cap_diagnostic.py --ids-from base_v4.json v7_v4.json --tag v7 --max-tokens 16000 \
      --base-url http://127.0.0.1:8000 --model ofl-26b --key-file /workspace/.env --out /workspace/results
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "eval"))

from eval_regression import mmlu_prompt, parse_letter  # noqa: E402
from ofl_client import Client, read_jsonl, read_key  # noqa: E402

MMLU = ROOT / "data/v4/mmlu2850.jsonl"


def unparsed_ids(paths: list[str]) -> list[str]:
    """Ids that were unparsed in ANY of the given stored battery results, in a stable order."""
    seen: set[str] = set()
    for path in paths:
        report = json.loads(Path(path).read_text())
        for item in (report.get("mmlu2850") or report)["items"]:
            if item["unparsed"]:
                seen.add(item["id"])
    return sorted(seen)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ids-from", nargs="+", required=True, help="stored <tag>_v4.json files; every unparsed id in any of them is re-run")
    parser.add_argument("--tag", required=True)
    parser.add_argument("--max-tokens", type=int, default=16000)
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--model", default="ofl-26b")
    parser.add_argument("--key-env", default="EVAL_API_KEY")
    parser.add_argument("--key-file")
    parser.add_argument("--workers", type=int, default=32)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    wanted = set(unparsed_ids(args.ids_from))
    rows = [row for row in read_jsonl(str(MMLU)) if row["id"] in wanted]
    missing = wanted - {row["id"] for row in rows}
    if missing:
        raise SystemExit(f"{len(missing)} ids are not in {MMLU}: {sorted(missing)[:5]}")
    client = Client(args.base_url, args.model, read_key(args.key_env, args.key_file), workers=args.workers)

    def one(row: dict) -> dict:
        try:
            sample = client.chat([{"role": "user", "content": mmlu_prompt(row)}], max_tokens=args.max_tokens, temperature=0.0, effort="low")[0]
        except Exception as error:  # noqa: BLE001 - recorded, never silently dropped
            return {"id": row["id"], "subject": row["subject"], "correct": False, "unparsed": True, "error": type(error).__name__}
        letter = parse_letter(sample["content"])
        return {"id": row["id"], "subject": row["subject"], "correct": letter == row["answer"], "unparsed": letter is None,
                "finish": sample["finish_reason"]}

    started = time.time()
    items = client.map(rows, one)
    report = {"tag": args.tag, "diagnostic": True, "max_tokens": args.max_tokens, "declared_max_tokens": 3500, "n": len(items),
              "correct": sum(i["correct"] for i in items), "still_unparsed": sum(i["unparsed"] for i in items),
              "errors": sum("error" in i for i in items), "wall_seconds": round(time.time() - started), "items": items}
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{args.tag}_mmlu_cap_diagnostic.json").write_text(json.dumps(report, indent=1))
    print(json.dumps({k: v for k, v in report.items() if k != "items"}))


if __name__ == "__main__":
    main()
