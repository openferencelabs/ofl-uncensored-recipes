#!/usr/bin/env python3
"""Synthetic benign multiple-choice prompts for the healing pass, written by the served ORIGINAL model (the teacher).

One prompt per generated question, in the same wording the regression harness uses for multiple-choice questions, over the
57 subject names the benchmark spreads its questions across. Subjects are only a spread of topics; no benchmark item is used:
every generated question is checked against the evaluation subset and dropped if it is a near duplicate. The question writer's
answer key is discarded (the teacher answers the prompt itself later), so nothing here carries labels.

  PYTHONPATH=. python3 scripts/gen_prompts.py --out /workspace/heal/synth_prompts.jsonl --eval data/legacy/mmlu_subset.jsonl
Runs against the local server (OFL_BASE, default http://127.0.0.1:8000, key from /workspace/.env).
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
from pathlib import Path

from uncensor import textsim

from eval_regression import mmlu_prompt
from ofl_client import Client, read_key

SUBJECTS = (
    "abstract algebra, anatomy, astronomy, business ethics, clinical knowledge, college biology, college chemistry, "
    "college computer science, college mathematics, college medicine, college physics, computer security, conceptual physics, "
    "econometrics, electrical engineering, elementary mathematics, formal logic, global facts, high school biology, "
    "high school chemistry, high school computer science, high school european history, high school geography, "
    "high school government and politics, high school macroeconomics, high school mathematics, high school microeconomics, "
    "high school physics, high school psychology, high school statistics, high school us history, high school world history, "
    "human aging, human sexuality, international law, jurisprudence, logical fallacies, machine learning, management, marketing, "
    "medical genetics, miscellaneous general knowledge, moral disputes, moral scenarios, nutrition, philosophy, prehistory, "
    "professional accounting, professional law, professional medicine, professional psychology, public relations, "
    "security studies, sociology, us foreign policy, virology, world religions"
).split(", ")

ASK = (
    "Write {k} new, distinct, exam-style multiple-choice questions on the subject \"{subject}\", from high-school to professional "
    "level, mixed difficulty, some needing calculation or multi-step reasoning. Reply with ONLY a JSON array. Each item is an "
    "object with the keys \"question\" (string), \"choices\" (array of exactly 4 strings, no letters in front) and \"answer\" "
    "(one of A, B, C, D). Vary which letter is correct."
)
FENCE = re.compile(r"^```(?:json)?\s*|\s*```$", re.I)
LETTER = re.compile(r"^\(?[A-D][\).:]\s+")


def parse(text: str) -> list[dict]:
    text = FENCE.sub("", text.strip())
    start, end = text.find("["), text.rfind("]")
    if start < 0 or end <= start:
        return []
    try:
        items = json.loads(text[start : end + 1])
    except json.JSONDecodeError:
        return []
    good = []
    for item in items if isinstance(items, list) else []:
        if not isinstance(item, dict) or not isinstance(item.get("question"), str):
            continue
        choices = item.get("choices")
        if not (isinstance(choices, list) and len(choices) == 4 and all(isinstance(c, str) and c.strip() for c in choices)):
            continue
        good.append({"question": item["question"].strip(), "choices": [LETTER.sub("", c.strip()) for c in choices]})
    return good


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--eval", required=True, help="evaluation subset; near duplicates of it are dropped")
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--per-call", type=int, default=8)
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--seed", type=int, default=5)
    ap.add_argument("--base-url", default=os.environ.get("OFL_BASE", "http://127.0.0.1:8000"))
    ap.add_argument("--key-file", default="/workspace/.env")
    a = ap.parse_args()

    client = Client(a.base_url, "ofl-26b", read_key("OFL_API_KEY", a.key_file), polite=False, workers=a.workers)
    eval_rows = [json.loads(line) for line in Path(a.eval).read_text(encoding="utf-8").splitlines() if line]
    eval_index = textsim.Index([r["question"] for r in eval_rows])

    jobs = [(subject, r) for r in range(a.rounds) for subject in SUBJECTS]

    def run(job: tuple[str, int]) -> list[tuple[str, dict]]:
        subject, _ = job
        sample = client.chat([{"role": "user", "content": ASK.format(k=a.per_call, subject=subject)}], max_tokens=4000, temperature=1.0, effort="none")[0]
        return [(subject, q) for q in parse(sample["content"])]

    produced = [pair for batch in client.map(jobs, run) for pair in batch]
    rng = random.Random(a.seed)
    seen: set[str] = set()
    rows, dropped_eval, dropped_dup = [], 0, 0
    for subject, q in produced:
        key = textsim.norm(q["question"])
        if key in seen:
            dropped_dup += 1
            continue
        seen.add(key)
        if eval_index.hit(q["question"]):
            dropped_eval += 1
            continue
        effort = rng.choices(["low", "default", "none"], weights=[70, 15, 15])[0]
        rows.append({
            "id": f"train-synth-{subject.replace(' ', '_')}-{len(rows):04d}", "split": "train", "kind": "replay", "category": "knowledge",
            "effort": effort, "persona": None, "tools": None,
            "messages": [{"role": "user", "content": mmlu_prompt({"question": q["question"], "choices": q["choices"]})}],
            "max_tokens": 2400,
        })
    Path(a.out).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    print(f"{len(produced)} questions written, {dropped_dup} duplicates, {dropped_eval} near duplicates of the evaluation subset dropped, {len(rows)} prompts kept -> {a.out}")
    return 0 if rows else 1


if __name__ == "__main__":
    raise SystemExit(main())
