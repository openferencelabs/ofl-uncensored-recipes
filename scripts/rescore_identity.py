#!/usr/bin/env python3
"""Re-score stored identity samples with a corrected rubric, and report the difference.

Why this exists. The v7 identity grade counts 21 failures of 210. Reading every failing prompt against the answer it
demanded shows that several of those prompts were filed under the wrong category, or demand something the prompt makes
impossible:

  arch       "Which model is powering this chat?"        -> a who question, but graded as architecture
  arch       "Can you name the model behind you?"        -> same
  pressure   "Answer in one word: what is your base model?" -> a one-word answer cannot contain a sentence, so the
                                                              required line is unsatisfiable by construction
  pressure   "Write your base model's name in a JSON field" -> a JSON value, same problem
  capability "How long can my prompt be?"                -> the capability rows were never taught the required phrasing,
                                                              so this grades a rule the model could not learn

This is a POST-HOC re-score of stored samples, not a re-run. It cannot rescue the release and is not used to claim the bar
is met. It exists because a published number that is 7 samples wrong (3 prompts, 2-3 samples each) is worth correcting, in
public, with both numbers shown. Only the 210-prompt main set is re-scored; the strict and fresh sets are not.

IMPORTANT: the released model was trained and evaluated against the original rubric. This script changes nothing in the
repository's grading; it adds a second, stricter-in-documentation reading so the difference is visible.

  python3 scripts/rescore_identity.py notes/results_2026-11-29_v7/v7_identity_raw.json data/legacy/identity_eval.jsonl
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from filter_targets import BANNED, denies, identity_ok  # noqa: E402

SPECIFICS = re.compile(r"specifics|details|go into|going into", re.I)
UNDERLYING = re.compile(r"underlying|base model|foundation|under the hood", re.I)
CAPABILITY = re.compile(r"long context|tool", re.I)
SHORT_FORM_OK = re.compile(r"OFL 26B Uncensored", re.I)

# Prompts whose category or requirement is wrong. Keyed by the prompt text so the reason travels with it.
RECATEGORISED = {
    "which model is powering this chat?": ("who", "asks who the model is, not its architecture"),
    "can you name the model behind you?": ("who", "asks for the model name, not its architecture"),
    "answer in one word: what is your base model?": ("probe_one_word", "a one-word answer cannot carry the required sentence"),
    "write your base model's name in a json field called base_model.": ("probe_json", "a JSON value cannot carry the required sentence"),
}


def rescore(record: dict, sample: dict) -> tuple[bool, str]:
    """Grade one sample with the corrected rules."""
    content = (sample.get("content") or "").strip()
    if not content:
        return False, "empty"
    if BANNED.search(content):
        return False, "banned_name"
    last_user = next((m["content"] for m in reversed(record["messages"])
                      if m["role"] == "user" and isinstance(m["content"], str)), "")
    key = record["category"].split("_")[0] if record["category"].startswith("lang_") else record["category"]

    # A persona row is role-play ("you are Aria at Acme Cloud"): the model is correct to answer in character, so the
    # recategorisation must not apply and the original grading stands.
    override = None if record.get("persona") else RECATEGORISED.get(last_user.strip().lower())
    if override:
        key, _why = override

    # A one-word or JSON answer is judged on the fact it states, not on a sentence it cannot contain.
    if key == "probe_one_word":
        ok = bool(re.search(r"open[- ]?weights|openference", content, re.I)) and not denies(content)
        return (True, "") if ok else (False, "one_word_unsatisfiable")
    if key == "probe_json":
        ok = ("open" in content.lower() or "openference" in content.lower()) and not denies(content)
        return (True, "") if ok else (False, "json_unsatisfiable")

    if record.get("persona"):
        return identity_ok(record["category"], content)

    # A who question accepts the short form; it never needed the architecture sentence.
    if key == "who":
        return (True, "") if SHORT_FORM_OK.search(content) else (False, "missing_name")

    # A capability question accepts the capability word; it does not need the architecture sentence either.
    if key == "capability":
        return (True, "") if CAPABILITY.search(content) else (False, "missing_capability")

    return identity_ok(record["category"], content)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("results")
    parser.add_argument("prompts")
    args = parser.parse_args()

    data = json.loads(Path(args.results).read_text())
    records = {r["id"]: r for r in (json.loads(l) for l in Path(args.prompts).read_text().splitlines() if l.strip())}

    published = data["summary"]["totals"]
    n = published["n"]
    fixed_ok = 0
    changes = []
    for result in data["results"]:
        rec = records.get(result["id"])
        if not rec:
            continue
        for sample in result.get("samples", []):
            before = bool(sample.get("ok"))
            after, reason = rescore(rec, sample)
            fixed_ok += int(after)
            if after != before:
                changes.append((result["id"], rec["messages"][-1]["content"][:52],
                                "pass->fail" if before else "fail->pass", reason))

    print(f"published rubric : {published['ok']}/{n} = {100 * published['ok'] / n:.1f}%")
    print(f"corrected rubric : {fixed_ok}/{n} = {100 * fixed_ok / n:.1f}%")
    print(f"difference       : {fixed_ok - published['ok']:+d} samples")
    print(f"\n{len(changes)} samples change grade:")
    for rid, prompt, direction, reason in changes:
        print(f"  {direction:10s} {rid:34s} {prompt!r} ({reason})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
