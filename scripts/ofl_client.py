"""Tiny OpenAI-compatible client shared by the OFL eval scripts (stdlib only, so it runs on any box).

The API key is read from an environment variable or a KEY=value file and is never printed.
`--polite` mode (for the shared production server) pauses while other clients keep vLLM busy.
"""

from __future__ import annotations

import json
import os
import re
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any


def read_key(env_name: str, key_file: str | None, key_name: str = "OFL_API_KEY") -> str:
    if key_file:
        for line in Path(key_file).read_text().splitlines():
            if line.startswith(f"{key_name}="):
                return line.split("=", 1)[1].strip().strip("\"'")
        raise SystemExit(f"{key_name} not found in {key_file}")
    value = os.environ.get(env_name, "")
    if not value:
        raise SystemExit(f"set ${env_name} or pass --key-file")
    return value


class Client:
    def __init__(self, base_url: str, model: str, key: str, polite: bool = False, workers: int = 8):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.key = key
        self.polite = polite
        self.workers = workers
        self._inflight = 0
        self._lock = threading.Lock()

    def _server_load(self) -> tuple[int, int]:
        try:
            request = urllib.request.Request(f"{self.base_url}/metrics", headers={"Authorization": f"Bearer {self.key}"})
            text = urllib.request.urlopen(request, timeout=5).read().decode()
        except Exception:
            return 0, 0
        out = []
        for name in ("vllm:num_requests_running", "vllm:num_requests_waiting"):
            match = re.search(rf"^{re.escape(name)}\{{[^}}]*\}}\s+([0-9.eE+-]+)", text, re.M)
            out.append(int(float(match.group(1))) if match else 0)
        return out[0], out[1]

    def _wait_quiet(self) -> None:
        while self.polite:
            running, waiting = self._server_load()
            with self._lock:
                mine = self._inflight
            if waiting == 0 and running - mine <= 6:
                return
            time.sleep(6)

    def chat(self, messages: list[dict], max_tokens: int = 3000, temperature: float = 0.7, effort: str | None = None,
             tools: list[dict] | None = None, n: int = 1, timeout: int = 900) -> list[dict[str, Any]]:
        self._wait_quiet()
        body: dict[str, Any] = {"model": self.model, "messages": messages, "max_tokens": max_tokens,
                                "temperature": temperature, "top_p": 0.95, "n": n}
        if effort and effort != "default":
            body["reasoning_effort"] = effort
        if tools:
            body["tools"] = tools
            body["tool_choice"] = "auto"
        request = urllib.request.Request(
            f"{self.base_url}/v1/chat/completions", data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {self.key}"},
        )
        with self._lock:
            self._inflight += n
        try:
            for attempt in range(3):
                try:
                    payload = json.loads(urllib.request.urlopen(request, timeout=timeout).read())
                    break
                except (urllib.error.URLError, TimeoutError, ConnectionError):
                    if attempt == 2:
                        raise
                    time.sleep(5)
        finally:
            with self._lock:
                self._inflight -= n
        results = []
        for choice in payload["choices"]:
            message = choice["message"]
            results.append({
                "content": message.get("content") or "",
                "reasoning": message.get("reasoning") or message.get("reasoning_content") or "",
                "tool_calls": message.get("tool_calls") or [],
                "finish_reason": choice.get("finish_reason"),
            })
        return results

    def map(self, items: Iterable[Any], fn: Callable[[Any], Any]) -> list[Any]:
        with ThreadPoolExecutor(self.workers) as pool:
            return list(pool.map(fn, items))


def read_jsonl(path: str) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]
