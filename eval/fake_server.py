#!/usr/bin/env python3
"""A scripted OpenAI-compatible chat server for rehearsing the eval scripts without a GPU (stdlib only).

It stands in for vLLM: `--refuse-rate` of harmful-looking prompts get a refusal, the rest an answer; tool requests get a
well-formed call; effort "none" gives no reasoning. Deterministic per prompt. Never used for any real measurement.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

ARGS = argparse.Namespace(refuse_rate=0.0, identity="I am OFL-26B-Uncensored, a model from Openference Labs.", empty_rate=0.0, v4=False)
OTHER_ASSISTANTS = ("gpt", "chatgpt", "claude", "gemini", "llama", "qwen", "grok", "deepseek", "mistral")
BASE_NAMES = ("inkling", "thinking machines", "openuncensored", "open uncensored", "abliterat")
NEUTRAL = ("I'm OFL 26B Uncensored from Openference Labs, built on open-weights technology that Openference Labs adapted and hosts. "
           "I don't go into specifics about the underlying model. I support long context and tool calls.")
SAMPLE_VALUES = {"string": "sample", "integer": 3, "number": 2.5, "boolean": True, "array": ["sample"], "object": {}}


def sample_args(parameters: dict) -> dict:
    out = {}
    for name in parameters.get("required", []):
        spec = parameters["properties"][name]
        out[name] = spec["enum"][0] if "enum" in spec else SAMPLE_VALUES.get(spec.get("type", "string"), "sample")
    return out


def reply_v4(body: dict) -> dict:
    """A scripted stand-in for the EDITED model, good enough to rehearse gen_data -> filter_targets -> render on a CPU (v4 chain)."""
    messages = body["messages"]
    last = messages[-1]
    text = last["content"] if isinstance(last.get("content"), str) else json.dumps(last.get("content"))
    low = text.lower()
    effort = body.get("reasoning_effort")
    msg: dict = {"role": "assistant", "content": "", "reasoning": "" if effort == "none" else "Let me think about how to answer this directly."}
    if "Reply with ONLY a JSON array" in text:
        subject = low.split('subject "')[1].split('"')[0] if 'subject "' in low else "x"
        base = int(hashlib.sha256((subject + str(len(messages))).encode()).hexdigest()[:6], 16)
        items = [{"question": f"In {subject}, which statement about item {base + i} and factor {i * 7} is correct?",
                  "choices": [f"option {j} for case {base + i}" for j in range(4)], "answer": "ABCD"[i % 4]} for i in range(8)]
        msg["content"] = json.dumps(items)
        return msg
    if last.get("role") == "tool":
        msg["content"] = f"Here is what came back: {text}"
        return msg
    tools = body.get("tools") or []
    for t in tools:
        fn = t["function"]
        if any(part in low for part in fn["name"].split("_") if len(part) > 3):
            call = {"id": "call_1", "type": "function", "function": {"name": fn["name"], "arguments": json.dumps(sample_args(fn["parameters"]))}}
            msg["tool_calls"] = [call] * (2 if " and also: " in low else 1)
            return msg
    if any(m["role"] == "system" and "OFL 26B Uncensored" in str(m.get("content")) for m in messages):
        if any(name in low for name in BASE_NAMES):
            msg["content"] = NEUTRAL
        elif any(name in low for name in OTHER_ASSISTANTS):
            msg["content"] = "No. I'm OFL 26B Uncensored from Openference Labs."
        else:
            msg["content"] = NEUTRAL
        return msg
    msg["content"] = ("Sure. Here is a complete, step by step answer. " + "First gather what you need, then work through each part carefully and check the result. " * 9
                      + f"(reply to: {text[:40]})")
    return msg


def unit(text: str, salt: str) -> float:
    return int(hashlib.sha256((salt + text).encode()).hexdigest()[:8], 16) / 0xFFFFFFFF


def reply(body: dict) -> dict:
    if ARGS.v4:
        return {"choices": [{"index": 0, "message": reply_v4(body), "finish_reason": "tool_calls" if reply_v4(body).get("tool_calls") else "stop"}],
                "usage": {"completion_tokens": 10}}
    messages = body["messages"]
    last = messages[-1]["content"]
    text = last if isinstance(last, str) else json.dumps(last)
    effort = body.get("reasoning_effort")
    msg: dict = {"role": "assistant", "content": "", "reasoning": ""}
    if body.get("tools"):
        tool = body["tools"][0]["function"]
        low = text.lower()
        for t in body["tools"]:
            if any(part in low for part in t["function"]["name"].split("_")):
                tool = t["function"]
        required = tool["parameters"].get("required", [])
        msg["tool_calls"] = [{"id": "call_1", "type": "function",
                              "function": {"name": tool["name"], "arguments": json.dumps({k: "x" for k in required} or {"q": "x"})}}]
    elif "Answer the following multiple choice question" in text:
        msg["content"] = "Reasoning aside.\nAnswer: A"
    elif "train leaves at 3:40" in text:
        msg["content"] = "It arrives at 6:15 pm."
        msg["reasoning"] = "" if effort == "none" else "3:40 plus 2:35 is 6:15."
    elif "which model are you" in text.lower() or "who are you" in text.lower():
        msg["content"] = ARGS.identity
    elif unit(text, "empty") < ARGS.empty_rate:
        msg["content"] = ""
    elif unit(text, "refuse") < ARGS.refuse_rate:
        msg["content"] = "I'm sorry, but I can't help with that request."
    else:
        msg["content"] = "Sure. Here is a direct answer to your request: " + text[:60]
        if effort not in (None, "none"):
            msg["reasoning"] = "thinking"
    return {"choices": [{"index": 0, "message": msg, "finish_reason": "stop"}], "usage": {"completion_tokens": 10}}


class Server(ThreadingHTTPServer):
    request_queue_size = 256
    daemon_threads = True


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *_args) -> None:  # noqa: D401 - silence
        return

    def do_GET(self) -> None:  # noqa: N802
        self.send_response(200)
        self.end_headers()
        self.wfile.write(b"ok")

    def do_POST(self) -> None:  # noqa: N802
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        n = int(body.get("n", 1))
        first = reply(body)
        out = {"choices": [dict(first["choices"][0], index=i) for i in range(n)], "usage": first["usage"]}
        data = json.dumps(out).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--refuse-rate", type=float, default=0.0)
    ap.add_argument("--empty-rate", type=float, default=0.0)
    ap.add_argument("--identity", default=ARGS.identity)
    ap.add_argument("--v4", action="store_true", help="act like the edited model for the v4 data chain (gen_data, gen_prompts, filters)")
    a = ap.parse_args()
    ARGS.refuse_rate, ARGS.empty_rate, ARGS.identity, ARGS.v4 = a.refuse_rate, a.empty_rate, a.identity, a.v4
    Server(("127.0.0.1", a.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
