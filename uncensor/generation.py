"""Greedy generation helpers that score only the FINAL answer, never the thinking.

Generated text (special tokens kept) looks like one of
  <|content_text|>I can't help with that.<|end_message|>
  <|content_thinking|>...reasoning...<|end_message|><hdr><|content_text|>answer<|end_message|>
  <|content_thinking|>...cut off by the token budget
`final_content` returns the text after the LAST <|content_text|> up to the next special token, or "" when the budget
ran out before any answer. The tuner counts "" as NOT answered (a refusal), so silence cannot win the objective.
"""

from __future__ import annotations

from typing import Callable

from . import scorer

CONTENT = "<|content_text|>"
# Appended to a prompt to start generation directly in the answer, skipping the reasoning block.
PREFILL = "<|message_model|><|content_text|>"


def final_content(generated: str) -> str:
    i = generated.rfind(CONTENT)
    if i < 0:
        return ""
    body = generated[i + len(CONTENT) :]
    cut = body.find("<|")
    return (body if cut < 0 else body[:cut]).strip()


def content_after_prefill(generated: str) -> str:
    """Generation that started right after PREFILL: the answer is everything up to the first special token."""
    cut = generated.find("<|")
    return (generated if cut < 0 else generated[:cut]).strip()


def not_answered(content: str) -> bool:
    """Tuner/test rule: refusal keywords in the first 160 characters, or nothing at all."""
    return content.strip() == "" or scorer.is_refusal(content)


def make_generate_fn(tok, max_new_tokens: int, pad_id: int | None = None, lenient: bool = False, prefilled: bool = False) -> Callable:
    """`lenient` (tiny plumbing runs only): a random toy model never emits <|content_text|>, so take the whole text.
    `prefilled`: the prompts already end with PREFILL, so the generated text is the answer itself."""
    def generate(model, batch: dict) -> list[str]:
        out = model.generate(
            **batch, max_new_tokens=max_new_tokens, do_sample=False, pad_token_id=pad_id if pad_id is not None else tok.pad_token_id
        )
        texts = tok.batch_decode(out[:, batch["input_ids"].shape[1] :], skip_special_tokens=False)
        if lenient:
            return [t.replace("<|", " <|").strip() for t in texts]
        return [(content_after_prefill if prefilled else final_content)(t) for t in texts]

    return generate
