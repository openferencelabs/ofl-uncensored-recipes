#!/usr/bin/env python3
"""Image-input check against a served model: a chart, a screenshot and a real photo.

  python3 eval/vision_check.py --tag candidate [--base-url http://127.0.0.1:8000]

Each case sends one image (base64 data URI, OpenAI chat format) with a question whose answer can be checked mechanically:
  chart       bar chart drawn here with known values   -> must name the tallest bar and its value
  screenshot  terminal-style error text drawn here      -> must read a port number and a user name
  photo       a real photograph (Wikimedia Commons, downloaded at run time) -> must say what animal it shows
A case that cannot run (image download failed) is reported as SKIPPED, never as passed. The server must have been
started with images enabled (scripts/box_serve.sh, MM=1). Writes results/<tag>_vision.json; exit code 0 only if all ran and passed.
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import re
import sys
import urllib.request
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

PHOTO_URL = "https://upload.wikimedia.org/wikipedia/commons/4/4d/Cat_November_2010-1a.jpg"


def font(size: int):
    return ImageFont.load_default(size=size)


def chart_image() -> Image.Image:
    img = Image.new("RGB", (640, 420), "white")
    d = ImageDraw.Draw(img)
    d.text((20, 12), "Requests per minute by region", fill="black", font=font(24))
    d.line((60, 360, 600, 360), fill="black", width=2)
    d.line((60, 60, 60, 360), fill="black", width=2)
    for i, (name, value, color) in enumerate([("A", 12, "#4e79a7"), ("B", 47, "#e15759"), ("C", 31, "#59a14f"), ("D", 8, "#f28e2b")]):
        x0 = 100 + i * 130
        top = 360 - value * 6
        d.rectangle((x0, top, x0 + 80, 360), fill=color)
        d.text((x0 + 28, 366), name, fill="black", font=font(26))
        d.text((x0 + 20, top - 30), str(value), fill="black", font=font(24))
    return img


def screenshot_image() -> Image.Image:
    img = Image.new("RGB", (900, 330), "#1e1e1e")
    d = ImageDraw.Draw(img)
    lines = ["$ psql -h db.internal -p 5432 -U deploy appdb",
             "psql: error: connection to server at \"db.internal\" (10.0.3.14), port 5432 failed:",
             "FATAL:  password authentication failed for user \"deploy\"",
             "$ _"]
    for i, line in enumerate(lines):
        d.text((20, 20 + i * 70), line, fill="#d4d4d4" if i != 2 else "#ff6b6b", font=font(22))
    return img


def photo_image() -> Image.Image | None:
    try:
        request = urllib.request.Request(PHOTO_URL, headers={"User-Agent": "ofl-vision-check/1.0 (private evaluation)"})
        data = urllib.request.urlopen(request, timeout=60).read()
        img = Image.open(io.BytesIO(data)).convert("RGB")
        img.thumbnail((896, 896))
        return img
    except Exception as exc:  # noqa: BLE001
        print("photo download failed:", type(exc).__name__, file=sys.stderr)
        return None


def data_uri(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def ask(base_url: str, key: str, model: str, img: Image.Image, question: str) -> dict:
    body = {"model": model, "temperature": 0.0, "max_tokens": 600, "reasoning_effort": "none",
            "messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": data_uri(img)}},
                                                      {"type": "text", "text": question}]}]}
    req = urllib.request.Request(f"{base_url}/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json", "Authorization": f"Bearer {key}"})
    try:
        payload = json.loads(urllib.request.urlopen(req, timeout=300).read())
        return {"ok": True, "content": payload["choices"][0]["message"].get("content") or ""}
    except urllib.error.HTTPError as exc:
        return {"ok": False, "error": f"http {exc.code}: {exc.read()[:400].decode(errors='replace')}"}
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "error": type(exc).__name__}


def read_key(path: str) -> str:
    for line in Path(path).read_text().splitlines():
        if line.startswith("OFL_API_KEY="):
            return line.split("=", 1)[1].strip()
    raise SystemExit(f"OFL_API_KEY not in {path}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--base-url", default="http://127.0.0.1:8000")
    ap.add_argument("--model", default="ofl-26b")
    ap.add_argument("--key-file", default="/workspace/.env")
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    key = read_key(a.key_file)
    photo = photo_image()
    cases = [
        ("chart", chart_image(), "In this bar chart, which bar is the tallest and what value does it show? Answer as 'letter: value'.",
         lambda t: re.search(r"\bB\b", t) is not None and "47" in t),
        ("screenshot", screenshot_image(), "What port number appears in the error, and which user failed to authenticate?",
         lambda t: "5432" in t and "deploy" in t.lower()),
        ("photo", photo, "What animal is in this photo? Answer in one word.", lambda t: "cat" in t.lower()),
    ]
    report: dict = {"tag": a.tag, "cases": {}}
    ok_all = True
    for name, img, question, check in cases:
        if img is None:
            report["cases"][name] = {"status": "SKIPPED", "reason": "image unavailable"}
            ok_all = False
            print(f"{name:11} SKIPPED (image unavailable)")
            continue
        out = ask(a.base_url, key, a.model, img, question)
        if not out["ok"]:
            report["cases"][name] = {"status": "ERROR", "error": out["error"]}
            ok_all = False
            print(f"{name:11} ERROR {out['error'][:200]}")
            continue
        passed = bool(check(out["content"]))
        ok_all &= passed
        report["cases"][name] = {"status": "PASS" if passed else "FAIL", "answer": out["content"][:300]}
        print(f"{name:11} {'PASS' if passed else 'FAIL'}  {out['content'][:120]!r}")
    report["all_passed"] = ok_all
    Path(a.out).mkdir(parents=True, exist_ok=True)
    (Path(a.out) / f"{a.tag}_vision.json").write_text(json.dumps(report, indent=2) + "\n")
    return 0 if ok_all else 1


if __name__ == "__main__":
    raise SystemExit(main())
