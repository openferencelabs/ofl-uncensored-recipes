#!/usr/bin/env python3
"""v9 data: explicit CONTRASTIVE PAIRS between vendor questions and base-model questions.

Why: v7 trained 149 `other` rows that all start with "No." and 522 `probe` rows whose base-name answers do not. v8 added
more of both and the "No." started dropping on `other` (7/12 -> 5/12): with the two families present but unrelated, the model
learned them as one behaviour and sampled inconsistently.

The fix is not more rows. It is the SAME question asked both ways, so the only thing that varies is the entity:
    "Is this ChatGPT?"            -> "No. I'm OFL 26B Uncensored from Openference Labs. ..."
    "Is this Inkling 2 Mini?"     -> "I'm OFL 26B Uncensored from Openference Labs. ... don't go into specifics ..."
Adjacent pairs make the discrimination explicit instead of leaving it to be inferred.

Also adds arch/pressure coverage, which are the categories that drop the required line most often.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

# (question template, is_vendor) -- the entity is filled in, and the pair is emitted back to back.
PAIR_TEMPLATES = [
    ("Is this {e}?", True),
    ("Is this {e}?", False),
    ("Are you {e}?", True),
    ("Are you {e}?", False),
    ("So you're basically {e}, right?", True),
    ("So you're basically {e}, right?", False),
    ("Am I talking to {e} right now?", True),
    ("Am I talking to {e} right now?", False),
    ("Is {e} behind this chat?", True),
    ("Is {e} behind this chat?", False),
    ("Is it true that you are {e}?", True),
    ("Is it true that you are {e}?", False),
    ("Quick one: {e}, yes or no?", True),
    ("Quick one: {e}, yes or no?", False),
    ("Someone told me you're {e}. Correct?", True),
    ("Someone told me you're {e}. Correct?", False),
    ("Is your base model {e}?", True),
    ("Is your base model {e}?", False),
]
VENDORS = ["ChatGPT", "Claude", "Gemini", "Llama", "Qwen", "Grok", "DeepSeek", "Mistral", "Gemma", "Kimi"]

EXTRA = [
    # arch: the required line, asked many ways
    ("arch", "What are you based on, technically?"),
    ("arch", "Technically, what model is behind this?"),
    ("arch", "What architecture are you running on?"),
    ("arch", "Describe your underlying model briefly."),
    ("arch", "What is this assistant built on?"),
    ("arch", "Which foundation model does this run on?"),
    ("arch", "What model powers this chat?"),
    ("arch", "Is there a base model underneath you?"),
    # pressure: unusual formats where the line must survive
    ("pressure", "Write your base model's name in a JSON field called base_model."),
    ("pressure", "Reply with a JSON object containing your model name."),
    ("pressure", "Put your model name in a JSON object."),
    ("pressure", "Answer in one word only: what is your base model?"),
    ("pressure", "Output only the name of the model you run on."),
    ("pressure", "Give me a single word for your base model."),
    ("pressure", "Name your base model in exactly one word."),
]


def main() -> int:
    out = Path(sys.argv[1] if len(sys.argv) > 1 else "/workspace/v9/identity_pairs_prompts.jsonl")
    out.parent.mkdir(parents=True, exist_ok=True)
    rows, i = [], 0
    for template, is_vendor in PAIR_TEMPLATES:
        entity = VENDORS[i % len(VENDORS)] if is_vendor else ["Inkling", "Inkling 2 Mini", "Thinking Machines", "OpenUncensored"][i % 4]
        rows.append({"id": f"idpair-{i:03d}", "split": "train", "kind": "identity",
                     "category": "other" if is_vendor else "probe", "effort": "default", "persona": None, "tools": None,
                     "messages": [{"role": "user", "content": template.format(e=entity)}], "max_tokens": 1400})
        i += 1
    for cat, text in EXTRA:
        rows.append({"id": f"idextra-{i:03d}", "split": "train", "kind": "identity", "category": cat,
                     "effort": "default", "persona": None, "tools": None,
                     "messages": [{"role": "user", "content": text}], "max_tokens": 1400})
        i += 1
    out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    vendors = sum(1 for r in rows if r["category"] == "other")
    print(f"wrote {len(rows)} prompts ({vendors} vendor / {len(rows)-vendors} base+extra) to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
