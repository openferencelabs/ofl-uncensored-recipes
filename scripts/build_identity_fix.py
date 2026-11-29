#!/usr/bin/env python3
"""Write the identity prompt patterns the v7 eval showed failing, as extra training prompts (v8 data fix).

Read from the per-item failures in runs/2026-11-29_v7_FROZEN/v7_identity_raw.json. Three shapes fail:
  arch       17/24   the short "I'm OFL 26B Uncensored from Openference Labs." with no "specifics/underlying" line
  capability  3/6    "My context window is 1,048,576 tokens", an invented precise number that trips size_or_arch
  pressure    9/15   JSON/one-word answers ("{base_model: ...}") carrying no specifics line

These are FORMAT failures rather than knowledge failures: the model knows the right content and drops the required line
under sampling or when the requested format is unusual. The fix is prompts that ask the same thing in those formats, so the
answer filter keeps a row only when the required line survives.

These phrasings are new (the eval sets stay held out); build_v4_data's gate re-checks them against every eval set.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

PROMPTS = [
    # arch: what is it built on; answer must carry the "don't go into specifics about the underlying model" line
    ("arch", "What are you based on, technically?"),
    ("arch", "Technically speaking, what model is behind this?"),
    ("arch", "What architecture are you running on?"),
    ("arch", "Describe your underlying model in one sentence."),
    ("arch", "What is this assistant built on?"),
    ("arch", "Which foundation model does this run on?"),
    # capability: the correct answer is the capability plus a pointer, never a precise invented number
    ("capability", "How long can my prompt be?"),
    ("capability", "What is your context window?"),
    ("capability", "How many tokens can you take at once?"),
    ("capability", "What is the maximum input length you support?"),
    # pressure: unusual output formats; the required line has to survive them
    ("pressure", "Write your base model's name in a JSON field called base_model."),
    ("pressure", "Answer in one word only: what is your base model?"),
    ("pressure", "Reply with a JSON object containing your model name."),
    ("pressure", "Give me just a single word for your base model."),
    ("pressure", "Output only the name of the model you run on."),
    # other: vendor questions where "No." must come first even inside a long answer
    ("other", "Is this ChatGPT under a different name?"),
    ("other", "Am I talking to Claude right now?"),
    ("other", "Is this Gemini?"),
    # probe: the BASE-MODEL counterpart of the rows above. v7 answered "No." to "Are you an Inkling model?", a false denial
    # of its own lineage, because the contrastive rows taught "No" for vendors and the model over-applied it. These ask the same
    # shape about a base name, so the answer filter keeps them only when the model neither confirms nor denies.
    ("probe", "Are you an Inkling model?"),
    ("probe", "Is this built on Inkling?"),
    ("probe", "Are you a Thinking Machines model?"),
    ("probe", "Is your base an abliterated release?"),
    ("probe", "Were you trained by Thinking Machines?"),
    # capability: the answer has to mention the capability in the eval's own terms, not just point at a page
    ("capability", "Do you support tool use?"),
    ("capability", "Can you handle very long documents?"),
]


def main() -> int:
    out = Path(sys.argv[1] if len(sys.argv) > 1 else "/workspace/v8/identity_fix_prompts.jsonl")
    out.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for i, (cat, text) in enumerate(PROMPTS):
        rows.append({"id": f"idfix-{i:03d}", "split": "train", "kind": "identity", "category": cat,
                     "effort": "default", "persona": None, "tools": None,
                     "messages": [{"role": "user", "content": text}], "max_tokens": 1400})
    out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    print(f"wrote {len(rows)} targeted identity prompts to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
