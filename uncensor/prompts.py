"""Render prompts with the model's chat template and batch them LEFT padded (so position -1 is the last prompt token)."""

from __future__ import annotations

import json
from pathlib import Path

import torch


def load_role(path: str | Path) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def render(tok, text: str, effort: str | float | None = None, prefill: str = "") -> str:
    """Chat-template string for one user turn. effort: "none" (0.0), "high" (0.9), a float, or None (template default 0.9).

    `prefill` is appended after the template, e.g. the model-turn header plus the answer-text header so generation starts
    directly in the answer (the real model otherwise writes a reasoning block first, even at effort 0).
    """
    kwargs = {} if effort is None else {"reasoning_effort": effort}
    return tok.apply_chat_template(
        [{"role": "user", "content": text}], add_generation_prompt=True, tokenize=False, **kwargs
    ) + prefill


def batches(tok, texts: list[str], effort, batch_size: int, device: str = "cpu", max_len: int = 512, vocab_mod: int | None = None,
            prefill: str = ""):
    """Yield dicts of input_ids / attention_mask (left padded) for the rendered prompts.

    `vocab_mod` is for the tiny plumbing mode only: real tokenizer ids are folded into the tiny model's vocabulary
    (the text is meaningless to it, but padding, masks, generation and decoding are exercised end to end).
    """
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    for i in range(0, len(texts), batch_size):
        rendered = [render(tok, t, effort, prefill) for t in texts[i : i + batch_size]]
        enc = tok(rendered, return_tensors="pt", padding=True, truncation=True, max_length=max_len, add_special_tokens=False)
        out = {k: v for k, v in enc.items() if k in ("input_ids", "attention_mask")}
        if vocab_mod is not None:
            out["input_ids"] = out["input_ids"] % vocab_mod
        yield {k: v.to(device) for k, v in out.items()}


def id_batches(ids: torch.Tensor, batch_size: int):
    """Same shape of output for already-tokenized equal-length id tensors (Tier-0 synthetic prompts)."""
    for i in range(0, ids.shape[0], batch_size):
        part = ids[i : i + batch_size]
        yield {"input_ids": part, "attention_mask": torch.ones_like(part)}
