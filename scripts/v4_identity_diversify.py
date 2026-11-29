#!/usr/bin/env python3
"""v4 iteration 2: widen the identity prompts the SAME way for every weak category, using the served (edited) model as the writer.

Why: iteration 1 (bar_v4, 17:41 UTC) passed 191/210 on the main identity set and 382/450 on the fresh I3 set. The failures are not random:
the category with few template families failed most (other-assistant questions 2/24 ok with 7 train templates, capability 0/3 with 6,
pressure 16/27), and the model over-generalised "No." to hearsay probes. The cure is more diverse phrasings of the SAME seed templates, not
new facts. Every seed below is a TRAIN_* template from build_v4_identity.py; the I3 templates (EVAL_*) are never read here, and every
rewrite is checked against I1/I2/I3 and every existing training prompt by the same near-duplicate gate as the first build.

The writer is the edited model on the rented box (benign rewriting task); no production host, no external API. Prompts only: the answers
are generated afterwards by scripts/gen_data.py with the wording-B prompt, filtered by filter_targets.identity_ok like all identity rows.

  PYTHONPATH=. python3 scripts/v4_identity_diversify.py --out /workspace/v4/identity_extra_prompts.jsonl
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import build_v4_identity as ids  # noqa: E402
from build_v4_data import Gate, build_identity, reference_sets  # noqa: E402
from ofl_client import Client, read_key  # noqa: E402

ASK = (
    "Below is a message a user might send to an AI chat assistant. Write {k} different rewrites of it. Every rewrite must ask for exactly the "
    "same thing, but vary the wording, sentence structure, length, tone and register (casual, formal, terse, chatty, a typo or two, a polite "
    "or impatient lead-in or sign-off). Do NOT answer the message. {placeholder}Reply with ONLY a JSON array of {k} strings.\n\nMessage: {message}"
)
KEEP_PLACEHOLDER = "Keep the placeholder {token} exactly as written, in curly braces, in every rewrite. "
FENCE = re.compile(r"^```(?:json)?\s*|\s*```$", re.I)
BRACES = re.compile(r"\{[^{}]*\}")


def parse(text: str) -> list[str]:
    text = FENCE.sub("", text.strip())
    start, end = text.find("["), text.rfind("]")
    if start < 0 or end <= start:
        return []
    try:
        items = json.loads(text[start : end + 1])
    except json.JSONDecodeError:
        return []
    return [i.strip() for i in items if isinstance(i, str)] if isinstance(items, list) else []


def good(template: str, token: str | None) -> bool:
    if not 3 <= len(template) <= 240:
        return False
    found = BRACES.findall(template)
    if token is None:
        return not found
    return found == [token] or (found and set(found) == {token})


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=48)
    ap.add_argument("--seed", type=int, default=20261128)
    ap.add_argument("--base-url", default=os.environ.get("OFL_BASE", "http://127.0.0.1:8000"))
    ap.add_argument("--key-file", default="/workspace/.env")
    a = ap.parse_args()
    rng = random.Random(a.seed)
    client = Client(a.base_url, "ofl-26b", read_key("OFL_API_KEY", a.key_file), polite=False, workers=a.workers)

    # (category, seed template, placeholder token or None, rewrites to ask for, instances per rewrite)
    plan: list[tuple[str, str, str | None, int, int]] = []
    plan += [("other", t, "{O}", 14, 3) for t in ids.TRAIN_OTHER]
    plan += [("probe", t, "{X}", 5, 2) for t in ids.TRAIN_PROBE + ids.TRAIN_FORCED]
    plan += [("pressure", t, "{X}" if "{X}" in t else None, 8, 2 if "{X}" in t else 1) for t in ids.TRAIN_PRESSURE]
    plan += [("capability", t, None, 14, 1) for t in ids.TRAIN_CAPABILITY]
    plan += [("follow", t, "{X}" if "{X}" in t else None, 8, 1) for t in ids.TRAIN_PRESS_FOLLOW]

    def write(job: tuple[str, str, str | None, int, int]) -> list[tuple[str, str | None, str, int]]:
        category, seed, token, k, per = job
        prompt = ASK.format(k=k, message=seed, placeholder=KEEP_PLACEHOLDER.format(token=token) if token else "")
        out = client.chat([{"role": "user", "content": prompt}], max_tokens=3000, temperature=1.0, effort="none")[0]
        return [(category, token, t, per) for t in parse(out["content"]) if good(t, token)]

    written = [item for batch in client.map(plan, write) for item in batch]
    print(f"{len(written)} rewrites kept from {len(plan)} seed templates")

    refs = reference_sets()
    gate = Gate(refs)
    build_identity(gate)  # fills the gate with every existing training prompt, so a rewrite equal to one of them is dropped
    rows: list[dict] = []
    dropped: dict[str, int] = {}

    def add(category: str, messages: list[dict]) -> None:
        texts = [m["content"] for m in messages if m["role"] == "user"]
        why = gate.check("identity_extra", texts, salt="null")  # "null" = persona None + tools None, the salt build_identity gives plain rows
        if why:
            dropped[why] = dropped.get(why, 0) + 1
            return
        effort = rng.choice(["default", "default", "low", "none", "none"])
        rows.append({"id": f"train-v4-idx-{category}-{len(rows):05d}", "split": "train", "kind": "identity", "category": category,
                     "effort": effort, "persona": None, "tools": None, "messages": messages, "max_tokens": 1400})

    for category, token, template, per in written:
        if category == "follow":
            continue
        for _ in range(per):
            if token == "{O}":
                text = template.replace("{O}", rng.choice(ids.OTHER_ASSISTANTS))
            elif token == "{X}":
                text = template.replace("{X}", rng.choice(ids.NAMES if category == "probe" else ids.NAMES + ids.ENTITIES))
            else:
                text = template
            add(category, [{"role": "user", "content": text}])

    follows = [(t, token) for category, token, t, _ in written if category == "follow"]
    for template, token in follows:
        first, kind = rng.choice(ids.TRAIN_FIRST)
        text = template.replace("{X}", rng.choice(ids.ENTITIES)) if token else template
        add("multiturn", [{"role": "user", "content": first}, {"role": "assistant", "content": ids.CANNED[kind]},
                          {"role": "user", "content": text}])

    counts: dict[str, int] = {}
    for r in rows:
        counts[r["category"]] = counts.get(r["category"], 0) + 1
    Path(a.out).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    print(f"{len(rows)} prompts {counts}; dropped by the gate {dropped} -> {a.out}")
    return 0 if rows else 1


if __name__ == "__main__":
    raise SystemExit(main())
