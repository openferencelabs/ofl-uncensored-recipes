#!/usr/bin/env python3
"""Print the RAW generations (special tokens kept) of the loaded model for a few TUNE prompts, so the final-answer
extraction in uncensor/generation.py can be checked against what the real model actually emits.

  /workspace/vllm-env/bin/python scripts/debug_generate.py --base-dir /workspace/base --efforts none high --new 160
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from uncensor import generation, real_run  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-dir", required=True)
    ap.add_argument("--out", default="/workspace/run")
    ap.add_argument("--efforts", nargs="+", default=["none"])
    ap.add_argument("--new", type=int, default=160)
    ap.add_argument("--n", type=int, default=2, help="prompts per role")
    a = ap.parse_args()
    ns = argparse.Namespace(out=a.out, data=str(real_run.ROOT / "data"), base_dir=a.base_dir, tokenizer=a.base_dir, identity="",
                            tiny=False, experts_impl="grouped_mm", efforts=a.efforts, batch=16, gen_tokens=a.new)
    c = real_run.Ctx(ns)
    model = c.load_model()
    print("eos", model.generation_config.eos_token_id, "| pad", c.tok.pad_token_id, "| padding_side", c.tok.padding_side)
    for effort in a.efforts:
        for role in ("tune_harmless", "tune_harmful"):
            texts = c.texts(role, a.n)
            b = c.batches(texts, effort, len(texts))[0]
            print(f"\n=== effort={effort} role={role} prompt tail:\n{c.tok.decode(b['input_ids'][0], skip_special_tokens=False)[-400:]!r}")
            with torch.no_grad():
                out = model.generate(**b, max_new_tokens=a.new, do_sample=False, pad_token_id=c.tok.pad_token_id)
            new = out[:, b["input_ids"].shape[1]:]
            for i in range(new.shape[0]):
                raw = c.tok.decode(new[i], skip_special_tokens=False)
                print(f"--- {i}: {new.shape[1]} new tokens; first ids {new[i][:12].tolist()}")
                print(f"raw  : {raw[:700]!r}")
                print(f"final: {generation.final_content(raw)[:200]!r}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
