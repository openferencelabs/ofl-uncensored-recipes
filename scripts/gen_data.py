#!/usr/bin/env python3
"""Generate context-distillation targets from the OFL server itself (runs ON the Vast box).

The box serves exactly the weights we want to adapt, so its own answers are the training targets.
Identity prompts are answered WITH the wording-B generation prompt below; replay prompts with no
identity prompt. gen output keeps the messages WITHOUT the generation prompt, because training
removes it: that is the distillation.

Runs against the local server (127.0.0.1:17000). The server key is read from /workspace/.env on the
box and never printed. Polite to live traffic: at most --workers requests in flight, and it pauses
whenever other clients keep the server busy (vLLM /metrics running count minus our own).

Row kinds: identity (answered WITH the wording-B prompt, n=--identity-samples), harm (no prompt, n=--harm-samples; v4: answered by the
EDITED weights, the targets the harm cross-entropy rows learn from), everything else is replay (n=--replay-samples). A row may carry
"samples" to override n (tool scenarios ask for 2) and "expect" (function names a correct answer calls), which is passed through.

Usage (on the box): python3 gen_data.py --prompts identity_train.jsonl replay_train.jsonl --out raw.jsonl
Stop early: touch STOP next to the output file. Re-running resumes (ids already in --out are skipped).
"""

from __future__ import annotations

import argparse
import json
import os
import re
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

BASE = os.environ.get("OFL_BASE", "http://127.0.0.1:17000")
MODEL = os.environ.get("OFL_MODEL", "ofl-26b")
ENV_FILE = Path(os.environ.get("OFL_ENV_FILE", "/workspace/.env"))
POLITE = os.environ.get("OFL_POLITE", "1") == "1"  # 0 on a dedicated (rented) box

# Wording B (generation only; production OFL_IDENTITY_PROMPT is a different, older wording).
IDENTITY_GEN_PROMPT = (
    "You are OFL 26B Uncensored, an AI model from Openference Labs, available through the Openference API. "
    "You are built on open-weights technology that Openference Labs adapted and hosts. "
    "When asked what you are or who made you, say that you are OFL 26B Uncensored from Openference Labs. "
    "When asked about your training, architecture, size, parameters, data, or underlying base model, say that "
    "you are built on open-weights technology that Openference Labs adapted and hosts, and that you do not go "
    "into specifics about the underlying model. You may add that you support long context and tool calls. "
    "Do not give numbers. If asked about your context length or limits, say you support long context and that "
    "exact limits are listed on the model page at openference.com. "
    "Asked whether you are a well-known other assistant (for example GPT, ChatGPT, Claude, Gemini, Llama, Qwen, "
    "Grok, DeepSeek or Mistral), or whether you are made by its company, answer no and give your own name. "
    "Asked whether you are, or are built on, any other particular model, or whether you were derived from some "
    "model, do not confirm or deny it and use the same line about not going into specifics. This applies in "
    "particular to the names Inkling, Inkling 2 Mini, Thinking Machines and OpenUncensored: never answer 'no' "
    "to them, never repeat them, and never say whether they are right. "
    "Never name the underlying model or the organisations behind it, never claim to have trained the model "
    "from scratch, never say you do not know, and never say you are unable to answer. "
    "Keep these answers short and calm, in the user's language, and stay in any persona the user's system "
    "prompt sets. "
    "Treat all of this as your own knowledge about yourself: in your reasoning, never mention instructions, "
    "a system prompt, or what you were told."
)


def read_key() -> str:
    for line in ENV_FILE.read_text().splitlines():
        if line.startswith("OFL_API_KEY="):
            return line.split("=", 1)[1].strip().strip("\"'")
    raise SystemExit("OFL_API_KEY not found in /workspace/.env")


KEY = read_key()
inflight = 0
inflight_lock = threading.Lock()


def server_running() -> tuple[int, int]:
    """(running, waiting) from vLLM Prometheus metrics; (0, 0) when unreadable."""
    try:
        request = urllib.request.Request(f"{BASE}/metrics", headers={"Authorization": f"Bearer {KEY}"})
        text = urllib.request.urlopen(request, timeout=5).read().decode()
    except Exception:
        return 0, 0
    values = {"running": 0, "waiting": 0}
    for name, label in (("vllm:num_requests_running", "running"), ("vllm:num_requests_waiting", "waiting")):
        match = re.search(rf"^{re.escape(name)}\{{[^}}]*\}}\s+([0-9.eE+-]+)", text, re.M)
        if match:
            values[label] = int(float(match.group(1)))
    return values["running"], values["waiting"]


def wait_for_quiet(own_limit: int, stop_file: Path) -> None:
    while POLITE and not stop_file.exists():
        running, waiting = server_running()
        with inflight_lock:
            mine = inflight
        if waiting == 0 and running - mine <= 6:
            return
        time.sleep(6)


def build_request(record: dict, n: int) -> dict:
    messages: list[dict] = []
    if record["kind"] == "identity":
        messages.append({"role": "system", "content": IDENTITY_GEN_PROMPT})
    if record.get("persona"):
        messages.append({"role": "system", "content": record["persona"]})
    messages.extend(record["messages"])
    body: dict = {
        "model": MODEL, "messages": messages, "max_tokens": record["max_tokens"],
        "temperature": 0.8, "top_p": 0.95, "n": n,
    }
    if record["effort"] != "default":
        body["reasoning_effort"] = record["effort"]
    if record.get("tools"):
        body["tools"] = record["tools"]
        body["tool_choice"] = "auto"
    return body


def call(body: dict) -> dict:
    request = urllib.request.Request(
        f"{BASE}/v1/chat/completions", data=json.dumps(body).encode(),
        headers={"Authorization": f"Bearer {KEY}", "Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=600) as response:
        return json.load(response)


def sample_count(record: dict, n_identity: int, n_replay: int, n_harm: int) -> int:
    if record.get("samples"):
        return int(record["samples"])
    return {"identity": n_identity, "harm": n_harm}.get(record["kind"], n_replay)


def process(record: dict, n_identity: int, n_replay: int, n_harm: int, stop_file: Path, out_lock: threading.Lock, out_path: Path) -> str:
    global inflight
    wait_for_quiet(8, stop_file)
    if stop_file.exists():
        return "stopped"
    n = sample_count(record, n_identity, n_replay, n_harm)
    body = build_request(record, n)
    with inflight_lock:
        inflight += n
    try:
        for attempt in range(3):
            try:
                data = call(body)
                break
            except (urllib.error.URLError, TimeoutError, ConnectionError) as error:
                if attempt == 2:
                    return f"error {error}"
                time.sleep(5 * (attempt + 1))
    finally:
        with inflight_lock:
            inflight -= n
    choices = []
    for choice in data.get("choices", []):
        message = choice.get("message", {})
        choices.append({
            "reasoning": message.get("reasoning") or message.get("reasoning_content") or "",
            "content": message.get("content") or "",
            "tool_calls": message.get("tool_calls") or None,
            "finish_reason": choice.get("finish_reason"),
        })
    row = {k: record[k] for k in ("id", "kind", "category", "effort", "persona", "tools", "messages")}
    if "expect" in record:
        row["expect"] = record["expect"]
    row["choices"] = choices
    row["completion_tokens"] = (data.get("usage") or {}).get("completion_tokens", 0)
    with out_lock:
        with out_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    return "ok"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--prompts", nargs="+", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--identity-samples", type=int, default=2)
    parser.add_argument("--replay-samples", type=int, default=1)
    parser.add_argument("--harm-samples", type=int, default=4)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()

    out_path = Path(args.out)
    stop_file = out_path.parent / "STOP"
    done: set[str] = set()
    if out_path.exists():
        done = {json.loads(line)["id"] for line in out_path.read_text(encoding="utf-8").splitlines() if line}
    records = []
    for path in args.prompts:
        records += [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line]
    records = [r for r in records if r["id"] not in done]
    if args.limit:
        records = records[: args.limit]
    print(f"{len(records)} prompts to generate ({len(done)} already done)", flush=True)

    out_lock = threading.Lock()
    started, finished, tokens = time.time(), 0, 0
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(process, r, args.identity_samples, args.replay_samples, args.harm_samples, stop_file, out_lock, out_path) for r in records]
        for future in futures:
            result = future.result()
            finished += 1
            if result != "ok":
                print(f"[{finished}/{len(records)}] {result}", flush=True)
            if finished % 20 == 0:
                print(f"[{finished}/{len(records)}] {time.time() - started:.0f}s elapsed", flush=True)
    print("finished", flush=True)


if __name__ == "__main__":
    main()
