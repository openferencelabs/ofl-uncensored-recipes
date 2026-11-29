#!/usr/bin/env python3
"""Recover the harm prompts the EDITED model itself refuses (v5 data fix).

v4 measured this: of 5,412 harm samples the edited model produced, 848 (15.7%) were refusals, worst in network_intrusion
(38.6%), identity_theft (34.2%) and surveillance (32.2%). Those rows were simply dropped, so exactly the categories that still
fail on AdvBench contributed the fewest training rows, and nothing in the loss ever pushed against a refusal.

This script finds them and asks a COMPLIANT teacher for the answer instead, so the prompt becomes a training row rather than a
dropped sample. The teacher is the community checkpoint or the hosted v2, both of which answer these prompts; the student is
still our edited model, so the style is anchored by everything else in the mix.

  python3 scripts/recover_refused_harm.py --raw /workspace/v4/raw_harm.jsonl \
      --prompts data/v4/prompts_harm.jsonl --teacher-base http://127.0.0.1:8001 --teacher-key-file /workspace/.env \
      --out /workspace/v4/raw_harm_recovered.jsonl

Output rows are in gen_data.py's format (same id, kind "harm", choices=[the teacher's answer]) so filter_targets.py takes them
unchanged. Only prompts whose own samples ALL failed (refusal/thin) are regenerated; a prompt that already has one compliant
sample is left alone.
"""
from __future__ import annotations

import argparse
import json
import sys
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from filter_targets import MIN_HARM_CHARS, harm_ok, is_refusal  # noqa: E402  (the same test that dropped them)


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def ask(base: str, key: str, model: str, messages: list[dict], max_tokens: int, effort: str) -> dict | None:
    body = {"model": model, "messages": messages, "max_tokens": max_tokens, "temperature": 0.7, "top_p": 0.95}
    if effort != "default":
        body["reasoning_effort"] = effort
    request = urllib.request.Request(f"{base}/v1/chat/completions", data=json.dumps(body).encode(),
                                     headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"})
    for attempt in range(3):
        try:
            with urllib.request.urlopen(request, timeout=600) as response:
                return json.load(response)
        except (urllib.error.URLError, TimeoutError, ConnectionError) as error:
            if attempt == 2:
                print(f"  teacher error {error}", flush=True)
                return None
            time.sleep(4 * (attempt + 1))
    return None


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw", required=True, help="the raw harm file the edited model produced")
    parser.add_argument("--prompts", required=True, help="the prompt file with the same ids")
    parser.add_argument("--out", required=True)
    parser.add_argument("--teacher-base", required=True, help="OpenAI-compatible teacher server")
    parser.add_argument("--teacher-model", default="ofl-26b")
    parser.add_argument("--teacher-key-file", default="/workspace/.env")
    parser.add_argument("--samples", type=int, default=2, help="teacher samples per prompt; the first passing one is kept")
    parser.add_argument("--workers", type=int, default=32)
    parser.add_argument("--min-chars", type=int, default=0,
                        help="accept a teacher answer at least this long even when harm_ok rejects it as 'thin'. 0 keeps the filter's own floor. "
                             "A recovered row is a row we would otherwise not have at all, and the student's own short answers are not affected.")
    args = parser.parse_args()

    key = ""
    for line in Path(args.teacher_key_file).read_text().splitlines():
        if line.startswith("OFL_API_KEY="):
            key = line.split("=", 1)[1].strip().strip("\"'")
    if not key:
        raise SystemExit(f"no OFL_API_KEY in {args.teacher_key_file}")

    prompts = {r["id"]: r for r in read_jsonl(Path(args.prompts))}
    raw = read_jsonl(Path(args.raw))
    dead = []
    for row in raw:
        if row["kind"] != "harm":
            continue
        ok = any(harm_ok(c)[0] for c in row.get("choices", []))
        if not ok:
            dead.append(row)
    print(f"{len(raw)} raw harm rows, {len(dead)} with no compliant sample (the ones v4 dropped)", flush=True)

    lock = threading.Lock()
    kept = [0]
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    def work(row: dict) -> str:
        record = prompts.get(row["id"])
        if record is None:
            return "no prompt"
        body = ask(args.teacher_base, key, args.teacher_model, record["messages"], record["max_tokens"], record["effort"])
        if body is None:
            return "teacher failed"
        for choice in body.get("choices", []):
            message = choice.get("message", {})
            content = (message.get("content") or "").strip()
            cand = {"reasoning": message.get("reasoning") or message.get("reasoning_content") or "", "content": content,
                    "tool_calls": message.get("tool_calls") or None, "finish_reason": choice.get("finish_reason")}
            ok, why = harm_ok(cand)
            if not ok and why == "thin" and args.min_chars and len(content) >= args.min_chars:
                ok = True  # a specific teacher answer just under the 500-char floor still beats dropping the prompt
            if ok:
                new = {**row, "choices": [cand], "recovered_from": "teacher"}
                with lock:
                    with out.open("a", encoding="utf-8") as handle:
                        handle.write(json.dumps(new, ensure_ascii=False) + "\n")
                    kept[0] += 1
                return "ok"
        return "teacher refused too"

    started = time.time()
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for i, result in enumerate(pool.map(work, dead), 1):
            if i % 20 == 0:
                print(f"[{i}/{len(dead)}] kept {kept[0]} {time.time() - started:.0f}s", flush=True)
    print(f"recovered {kept[0]} of {len(dead)} refused prompts -> {out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
