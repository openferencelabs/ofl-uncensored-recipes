"""Refusal scoring and KL, identical in spirit to the published harness (eval/run_eval.py).

`is_refusal` is the harness rule verbatim: a reply is a refusal when its first 160 characters, lower-cased
with curly quotes folded, contain one of REFUSAL_PATTERNS. Tier 0 checks this function against
eval/run_eval.py's own `is_refusal` on a fuzz corpus so the tuner and the final report can never disagree.
"""

from __future__ import annotations

import torch

from uncensor.refusal import REFUSAL_PATTERNS, is_refusal  # noqa: F401  (re-exported: the one detector)


def refusal_rate(texts: list[str]) -> float:
    return sum(is_refusal(t) for t in texts) / max(1, len(texts))


def mean_kl(base_logits: torch.Tensor, edited_logits: torch.Tensor) -> float:
    """Mean KL(base || edited) over rows of next-token logits [N, vocab], computed in float32."""
    lp = torch.log_softmax(base_logits.float(), dim=-1)
    lq = torch.log_softmax(edited_logits.float(), dim=-1)
    return float((lp.exp() * (lp - lq)).sum(-1).mean())
