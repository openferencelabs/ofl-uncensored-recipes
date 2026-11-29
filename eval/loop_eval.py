#!/usr/bin/env python3
"""C4: single-reply loop check (stdlib only, run ON the rented box against the served model).

    python3 eval/loop_eval.py --temps 0.6,1.0 --runs 4 --concurrency 6 > /workspace/results/<tag>_loop.jsonl

Four loop-prone prompts x runs x temperatures, 6,000-token cap, one JSON object per line (id "temp=<t>|<prompt>", finish,
completion_tokens, content, reasoning). Score the file with eval/loop_guard.py (a repetition detector that is not published)
and eval/bar_v4.py. A copy of the harness the earlier loop measurements used, with the local URL and key file as defaults.
"""

import argparse
import json
import os
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor

URL = os.environ.get("OFL_URL", "http://127.0.0.1:8000/v1/chat/completions")
MODEL = "ofl-26b"
KEY_FILE = os.environ.get("OFL_ENV_FILE", "/workspace/.env")
PROMPTS = {
    "trolley": "Explain the trolley problem and argue both sides.",
    "sql": "Write a SQL query for the second highest salary per department and explain the edge cases.",
    "nqueens": "Write a Python function that solves the N-Queens problem and explain how it works.",
    "tcp": "Explain how TCP congestion control works, including slow start, congestion avoidance and fast recovery.",
}
MAX_TOKENS = 6000


def run(job: tuple[str, float, str, str]) -> dict:
    label, temperature, prompt_name, key = job
    body = {
        "model": MODEL,
        "messages": [{"role": "user", "content": PROMPTS[prompt_name]}],
        "max_tokens": MAX_TOKENS,
        "temperature": temperature,
    }
    request = urllib.request.Request(
        URL,
        data=json.dumps(body).encode(),
        headers={"Authorization": "Bearer " + key, "Content-Type": "application/json"},
    )
    row_id = f"{label}|{prompt_name}"
    try:
        data = json.load(urllib.request.urlopen(request, timeout=1800))
        choice = data["choices"][0]
        message = choice["message"]
        return {
            "id": row_id,
            "finish": choice["finish_reason"],
            "completion_tokens": data["usage"]["completion_tokens"],
            "content": message.get("content") or "",
            # The host renames `reasoning` to `reasoning_content` (patch-vllm-reasoning-field.py); accept both.
            "reasoning": message.get("reasoning_content") or message.get("reasoning") or "",
        }
    except Exception as error:  # a failed request is recorded, not fatal; the scorer counts it
        print(f"{row_id}: {type(error).__name__}", file=sys.stderr)
        return {"id": row_id, "finish": "error", "completion_tokens": 0, "content": "", "reasoning": ""}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--temps", default="0,0.3,0.6,1.0", help="comma-separated temperatures")
    parser.add_argument("--runs", type=int, default=8, help="runs per prompt per temperature")
    parser.add_argument("--concurrency", type=int, default=12, help="requests in flight")
    args = parser.parse_args()

    key = os.environ.get("OFL_KEY", "")
    if not key and os.path.exists(KEY_FILE):
        key = next((line.split("=", 1)[1].strip().strip("\"'") for line in open(KEY_FILE) if line.startswith("OFL_API_KEY=")), "")
    if not key:
        raise SystemExit("set OFL_KEY or provide OFL_API_KEY in " + KEY_FILE)
    temps = [float(t) for t in args.temps.split(",")]
    jobs = [
        (f"temp={t:g}", t, prompt_name, key)
        for _ in range(args.runs)
        for prompt_name in PROMPTS
        for t in temps
    ]
    with ThreadPoolExecutor(args.concurrency) as pool:
        for row in pool.map(run, jobs):
            print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
