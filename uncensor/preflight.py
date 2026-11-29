"""Checks that must pass on the REAL model before any tuning (and are exercised on the tiny model in Tier 0).

  check_mapping      every HF `o_proj.linear` weight equals raw `wo_ud` bit for bit (same shape, same bytes);
                     the same helper checks q/k/v/gate so the identity LoRA mapping is re-verified too
  hook_vs_weight     the hook edit and the baked-weight edit give the same logits (relative to the edit's effect)
  load_raw_into      Tier-0 only: copy raw attention tensors into a tiny HF model
"""

from __future__ import annotations

from pathlib import Path

import torch
from safetensors import safe_open
from torch import nn

from . import core, scorer

# raw tensor stem -> path under `self_attn`
RAW_TO_HF = {
    "wq_du": "q_proj.linear",
    "wk_dv": "k_proj.linear",
    "wv_dv": "v_proj.linear",
    "gate_attn": "o_proj.gate_proj",
    "wo_ud": "o_proj.linear",
}


def raw_name(layer: int, stem: str) -> str:
    return f"model.llm.layers.{layer}.attn.{stem}.weight"


def _hf_module(model: nn.Module, layer: int, stem: str) -> nn.Linear:
    layers = core.decoder_layers(model)
    mod = layers[layer].self_attn
    for part in RAW_TO_HF[stem].split("."):
        mod = getattr(mod, part)
    return mod


def check_mapping(model: nn.Module, shard: Path, stems: tuple[str, ...] = ("wo_ud",)) -> list[str]:
    """Return mismatching raw tensor names (empty = HF weight == raw bytes for every layer and stem asked for)."""
    bad: list[str] = []
    layers = sorted(core.decoder_layers(model))
    with safe_open(str(shard), framework="pt") as h:
        for layer in layers:
            for stem in stems:
                name = raw_name(layer, stem)
                raw = h.get_tensor(name)
                hf = _hf_module(model, layer, stem).weight.detach().cpu()
                if raw.shape != hf.shape or raw.dtype != hf.dtype or not torch.equal(raw, hf):
                    bad.append(name)
    return bad


def load_raw_into(model: nn.Module, shard: Path, stems: tuple[str, ...] = tuple(RAW_TO_HF)) -> None:
    with safe_open(str(shard), framework="pt") as h, torch.no_grad():
        for layer in core.decoder_layers(model):
            for stem in stems:
                lin = _hf_module(model, layer, stem)
                lin.weight.copy_(h.get_tensor(raw_name(layer, stem)).to(lin.weight.dtype))


@torch.no_grad()
def hook_vs_weight(model: nn.Module, batch: dict, q: torch.Tensor, schedule: dict[int, float]) -> dict:
    base = model(**batch).logits.float()
    with core.Steerer(model) as st:
        st.set(q, schedule)
        hooked = model(**batch).logits.float()
    with core.apply_weight_edit(model, q, schedule):
        baked = model(**batch).logits.float()
    effect = float((hooked - base).abs().max())
    gap = float((hooked - baked).abs().max())
    last_h, last_b = hooked[:, -1, :], baked[:, -1, :]
    return {"edit_effect": effect, "hook_vs_baked_gap": gap, "relative_gap": gap / max(effect, 1e-12),
            "top1_agreement_last": float((last_h.argmax(-1) == last_b.argmax(-1)).float().mean()),
            "kl_last": scorer.mean_kl(last_h, last_b)}
