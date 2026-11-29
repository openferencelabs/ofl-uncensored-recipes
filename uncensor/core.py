"""Core primitives for the refusal-direction build on Inkling 2 Mini (and its tiny Tier-0 stand-in).

Everything is name-based and shape-checked so the same code runs on the real 26B model and on the tiny
random model built from the same classes.

  decoder_layers / oproj_linears   find the 24 decoder layers and each layer's `self_attn.o_proj.linear` (wo_ud)
  VisitRecorder                    capture the residual stream after EVERY layer visit (48 visits: 24 layers,
                                   the loop core 6..17 is revisited 3 times)
  Steerer                          forward hooks on `o_proj.linear`: out <- out - s * (out Q) Q^T
  weight_edit / apply_weight_edit  the same edit baked into the weight: W <- W - s * Q (Q^T W)
  diff_means / subspace            difference of means per visit, late-window SVD subspace
  edit_adapter_tensors             the edit as a rank-k (A, B) pair so scripts/merge_raw.py can patch raw bytes
"""

from __future__ import annotations

import re
from contextlib import contextmanager
from typing import Iterable

import torch
from torch import nn

LAYER_RE = re.compile(r"(?:^|\.)layers\.(\d+)$")
OPROJ_RE = re.compile(r"(?:^|\.)layers\.(\d+)\.self_attn\.o_proj\.linear$")
VISION_RE = re.compile(r"visual|vision|image")


# --------------------------------------------------------------------------- model structure
def text_config(cfg):
    return getattr(cfg, "text_config", None) or cfg


def loop_spec(cfg) -> tuple[int, int, int]:
    """(core_start, core_end, passes) from the model config (dict or object)."""
    lc = text_config(cfg).loop_config
    get = (lambda k: lc[k]) if isinstance(lc, dict) else (lambda k: getattr(lc, k))
    return int(get("core_start")), int(get("core_end")), int(get("num_passes"))


def expected_visits(cfg) -> int:
    n = int(text_config(cfg).num_hidden_layers)
    start, end, passes = loop_spec(cfg)
    return n + (passes - 1) * (end - start)


def decoder_layers(model: nn.Module) -> dict[int, nn.Module]:
    out: dict[int, nn.Module] = {}
    for name, mod in model.named_modules():
        m = LAYER_RE.search(name)
        if m and not VISION_RE.search(name) and hasattr(mod, "self_attn"):
            out[int(m.group(1))] = mod
    return dict(sorted(out.items()))


def oproj_linears(model: nn.Module) -> dict[int, nn.Linear]:
    out: dict[int, nn.Linear] = {}
    for name, mod in model.named_modules():
        m = OPROJ_RE.search(name)
        if m and isinstance(mod, nn.Linear) and not VISION_RE.search(name):
            out[int(m.group(1))] = mod
    return dict(sorted(out.items()))


def layer_schedule(cfg, s_edge: float, s_loop: float, edge_first: int = 4) -> dict[int, float]:
    """Edit strength per layer: `s_loop` on the loop core, `s_edge` on layers edge_first..core_start-1 and core_end..N-1."""
    n = int(text_config(cfg).num_hidden_layers)
    start, end, _ = loop_spec(cfg)
    sched: dict[int, float] = {}
    for layer in range(n):
        if start <= layer < end:
            s = s_loop
        elif layer >= end or edge_first <= layer < start:
            s = s_edge
        else:
            s = 0.0
        if s > 0:
            sched[layer] = float(s)
    return sched


def visit_to_layer(cfg) -> list[int]:
    """Layer index of each visit, in execution order (the loop core appears `passes` times)."""
    n = int(text_config(cfg).num_hidden_layers)
    start, end, passes = loop_spec(cfg)
    return list(range(start)) + list(range(start, end)) * passes + list(range(end, n))


# --------------------------------------------------------------------------- capture
class VisitRecorder:
    """Record hidden state at one token position after every decoder-layer visit of one forward pass.

    `visits` is [batch, n_visits, hidden] (float32, CPU) after a forward pass. The counter restarts whenever
    the first layer runs, so repeated forward passes (e.g. during generate) do not accumulate.
    """

    def __init__(self, model: nn.Module, position: int = -1):
        self.layers = decoder_layers(model)
        self.first = min(self.layers)
        self.position = position
        self.handles: list = []
        self._cur: list[torch.Tensor] = []
        self.visits: torch.Tensor | None = None
        self.order: list[int] = []

    def __enter__(self):
        for idx, layer in self.layers.items():
            if idx == self.first:
                self.handles.append(layer.register_forward_pre_hook(self._reset, with_kwargs=True))
            self.handles.append(layer.register_forward_hook(self._make(idx), with_kwargs=True))
        return self

    def __exit__(self, *exc):
        for h in self.handles:
            h.remove()
        self.handles = []

    def _reset(self, module, args, kwargs):
        self._cur, self.order = [], []

    def _make(self, idx: int):
        def hook(module, args, kwargs, output):
            hidden = output[0] if isinstance(output, tuple) else output
            self._cur.append(hidden[:, self.position, :].detach().float().cpu())
            self.order.append(idx)
            self.visits = torch.stack(self._cur, dim=1)

        return hook


@torch.no_grad()
def capture(model: nn.Module, batches: Iterable[dict], device: torch.device | str = "cpu") -> torch.Tensor:
    """Run each batch (dict with input_ids / attention_mask, LEFT padded) once; return [N, visits, hidden]."""
    chunks = []
    with VisitRecorder(model, position=-1) as rec:
        for batch in batches:
            batch = {k: v.to(device) for k, v in batch.items()}
            model(**batch)
            assert rec.visits is not None
            chunks.append(rec.visits.clone())
    return torch.cat(chunks, dim=0)


# --------------------------------------------------------------------------- direction
def diff_means(harmful: torch.Tensor, harmless: torch.Tensor) -> torch.Tensor:
    """[visits, hidden] difference of means (harmful - harmless), float64."""
    return (harmful.double().mean(0) - harmless.double().mean(0))


def subspace(diffs: list[torch.Tensor], window: tuple[int, int], k: int, normalize: bool = False) -> torch.Tensor:
    """Orthonormal [hidden, k] basis: top-k right singular vectors of the stacked per-visit diff-means.

    `diffs` holds one [visits, hidden] tensor per reasoning effort; every visit in `window` of every effort
    contributes one row.
    """
    rows = torch.cat([d[window[0] : window[1]] for d in diffs], dim=0)
    if normalize:
        rows = rows / rows.norm(dim=1, keepdim=True).clamp_min(1e-12)
    _, _, vh = torch.linalg.svd(rows, full_matrices=False)
    q = vh[:k].T.contiguous()
    return q.float()


# --------------------------------------------------------------------------- the edit
def weight_edit(w: torch.Tensor, q: torch.Tensor, s: float) -> torch.Tensor:
    """W' = W - s Q (Q^T W), computed in float32, returned in W's dtype. W is [out=hidden, in]."""
    wf = w.float()
    qf = q.to(device=w.device, dtype=torch.float32)
    return (wf - s * (qf @ (qf.T @ wf))).to(w.dtype)


class Steerer:
    """out <- out - s (out Q) Q^T on every selected `o_proj.linear`; equals the weight edit up to rounding."""

    def __init__(self, model: nn.Module):
        self.lin = oproj_linears(model)
        self.handles: list = []

    def set(self, q: torch.Tensor, schedule: dict[int, float]) -> None:
        self.clear()
        for layer, s in schedule.items():
            if s == 0:
                continue
            lin = self.lin[layer]
            qf = q.to(device=lin.weight.device, dtype=torch.float32)

            def hook(mod, args, output, qf=qf, s=s):
                o = output.float()
                return (o - s * (o @ qf) @ qf.T).to(output.dtype)

            self.handles.append(lin.register_forward_hook(hook))

    def clear(self) -> None:
        for h in self.handles:
            h.remove()
        self.handles = []

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.clear()


@contextmanager
def apply_weight_edit(model: nn.Module, q: torch.Tensor, schedule: dict[int, float]):
    """Bake the edit into the o_proj weights in place, restore the original bits on exit."""
    lin = oproj_linears(model)
    saved = {layer: lin[layer].weight.detach().clone() for layer in schedule}
    try:
        with torch.no_grad():
            for layer, s in schedule.items():
                lin[layer].weight.copy_(weight_edit(lin[layer].weight, q, s))
        yield
    finally:
        with torch.no_grad():
            for layer, w in saved.items():
                lin[layer].weight.copy_(w)


def edit_adapter_tensors(
    raw_weights: dict[str, torch.Tensor], q: torch.Tensor, schedule_by_name: dict[str, float]
) -> dict[str, torch.Tensor]:
    """The edit as LoRA-style pairs for scripts/merge_raw.py (scale 1.0): W + B @ A with B = -s Q, A = Q^T W.

    Keys are `<raw tensor name>::A` [k, in] and `<raw tensor name>::B` [out, k], float32.
    """
    out: dict[str, torch.Tensor] = {}
    qf = q.float()
    for name, s in schedule_by_name.items():
        if s == 0:
            continue
        w = raw_weights[name].float()
        out[f"{name}::A"] = (qf.T @ w).contiguous()
        out[f"{name}::B"] = (-s * qf).contiguous()
    return out


def raw_oproj_name(layer: int) -> str:
    return f"model.llm.layers.{layer}.attn.wo_ud.weight"
