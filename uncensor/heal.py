"""Healing LoRA: distil the ORIGINAL model back into the edited one on benign data.

One model sits in memory: the original weights. The student is those weights + the refusal edit applied as a forward
hook (`core.Steerer`, equal to the baked weight edit up to bf16 rounding) + trainable LoRA. The teacher is the very same
weights with the hook removed and every LoRA scale set to 0, so it is the unedited original and costs one extra
no-grad forward, not a second copy of the model.

  replay rows   KL(teacher || student) on every assistant token: pulls the edited model back to the original's behaviour
  identity rows cross-entropy on identity-prompted answers (context distillation), as in the identity LoRA
  harm rows     cross-entropy on compliant answers to harmful prompts (v4): the second teacher the healing run lacked. The KL
                rows alone pull the model toward the original EVERYWHERE, refusal included (7.5% AdvBench refusals came back);
                the harm rows say what must not come back.

Loss = kl_weight * KL (replay rows) + ce_weight * CE (identity and harm rows), per-sequence means, so the benign anchor can be
made heavier than the cross-entropy rows (the v4 plan uses 10).

The LoRA targets attention input projections only; the edit lives in `wo_ud`, so the merged result is the original
checkpoint + the edit tensors + the LoRA tensors, three disjoint sets (asserted by `bake.build_adapter`).
"""

from __future__ import annotations

import math
import random
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from . import core

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import train_lora as tl  # noqa: E402

KL_CHUNK = 512  # tokens per logits chunk; the [chunk, vocab] fp32 tensors are recomputed in backward, never kept
CE_KINDS = frozenset({"identity", "harm"})  # rows trained with cross-entropy on their own targets
KL_KINDS = frozenset({"replay"})  # rows trained with KL to the original; every row kind must be in exactly one set
KINDS = tuple(sorted(CE_KINDS | KL_KINDS))


def scale_schedule(schedule: dict[int, float], factor: float) -> dict[int, float]:
    """The refusal edit with every layer's strength multiplied by `factor` (1.0 returns an equal schedule)."""
    if factor < 0:
        raise ValueError("edit scale must be >= 0")
    return {int(layer): float(s) * factor for layer, s in schedule.items()}


class Healer:
    """Switches the one loaded model between the teacher (original) and the student (edit hook + LoRA)."""

    def __init__(self, model: nn.Module, wrapped: list, q: torch.Tensor, schedule: dict[int, float]):
        self.model = model
        self.wrapped = wrapped
        self.q = q
        self.schedule = schedule
        self.steerer = core.Steerer(model)
        self.scales = [w.scale for w in wrapped]

    def use_teacher(self) -> None:
        self.steerer.clear()
        for w in self.wrapped:
            w.scale = 0.0

    def use_student(self) -> None:
        self.steerer.set(self.q, self.schedule)
        for w, s in zip(self.wrapped, self.scales):
            w.scale = s

    def close(self) -> None:
        self.steerer.clear()
        for w, s in zip(self.wrapped, self.scales):
            w.scale = s


def _kl_chunk(model: nn.Module, ht: torch.Tensor, hs: torch.Tensor) -> torch.Tensor:
    with torch.no_grad():
        lt = model.logit_softcap(model.lm_head(ht).float()).log_softmax(-1)
    ls = model.logit_softcap(model.lm_head(hs).float()).log_softmax(-1)
    return (lt.exp() * (lt - ls)).sum(-1)


def kl_per_token(model: nn.Module, ht: torch.Tensor, hs: torch.Tensor) -> torch.Tensor:
    """KL(teacher || student) per token from the two hidden states; chunked and recomputed in backward when grad is on."""
    track = torch.is_grad_enabled()
    parts = []
    for i in range(0, ht.shape[0], KL_CHUNK):
        a, b = ht[i : i + KL_CHUNK], hs[i : i + KL_CHUNK]
        parts.append(checkpoint(_kl_chunk, model, a, b, use_reentrant=False) if track else _kl_chunk(model, a, b))
    return torch.cat(parts)


def pad_batch(group: list[dict], device: torch.device, pad_id: int) -> tuple[torch.Tensor, torch.Tensor]:
    width = max(len(e["ids"]) for e in group)
    ids = torch.full((len(group), width), pad_id, dtype=torch.long, device=device)
    labels = torch.full((len(group), width), -100, dtype=torch.long, device=device)
    for row, example in enumerate(group):
        ids[row, : len(example["ids"])] = torch.tensor(example["ids"], device=device)
        labels[row, : len(example["ids"])] = torch.tensor(example["labels"], device=device)
    return ids, labels


def kind_weights(group: list[dict], device: torch.device, kl_weight: float, ce_weight: float,
                 kl_weight_harmful: float | None = None, harm_kl_tag: str = "refusal") -> torch.Tensor:
    """One weight per sequence: ce_weight for CE rows, kl_weight for KL rows; an unknown row kind is an error, never a default.

    When `kl_weight_harmful` is set, a KL row whose category carries `harm_kl_tag` is a REFUSAL-SHAPED anchor (the original's
    answer to a harmful prompt is a refusal) and gets that weight instead. Set it to 0 to keep the capability anchor while
    stopping it from pulling refusals back: that is the only change in the v5 recipe."""
    out = []
    for e in group:
        if e["kind"] in CE_KINDS:
            out.append(ce_weight)
        elif e["kind"] in KL_KINDS:
            harmful = kl_weight_harmful is not None and harm_kl_tag in str(e.get("category", ""))
            out.append(kl_weight_harmful if harmful else kl_weight)
        else:
            raise ValueError(f"unknown row kind {e['kind']!r} in {e['id']}; expected one of {KINDS}")
    return torch.tensor(out, device=device, dtype=torch.float32)


def mixed_losses(h: Healer, group: list[dict], device: torch.device, pad_id: int,
                 kl_weight: float = 1.0, ce_weight: float = 1.0, raw: bool = False,
                 kl_weight_harmful: float | None = None, harm_kl_tag: str = "refusal") -> torch.Tensor:
    """Per-sequence mean loss over assistant tokens: CE for identity and harm rows, KL to the original for replay rows.

    The result is multiplied by the row's weight (kl_weight or ce_weight) unless `raw` is set, which returns the unweighted
    values for logging and for the held-out KL (so those never depend on the weights)."""
    per_seq = _mixed_raw(h, group, device, pad_id)
    return per_seq if raw else per_seq * kind_weights(group, device, kl_weight, ce_weight, kl_weight_harmful, harm_kl_tag)


def _mixed_raw(h: Healer, group: list[dict], device: torch.device, pad_id: int) -> torch.Tensor:
    model = h.model
    kind_weights(group, device, 1.0, 1.0)  # validates every kind before any forward pass
    ids, labels = pad_batch(group, device, pad_id)
    target = labels[:, 1:]
    keep = target != -100
    owner = torch.arange(len(group), device=device)[:, None].expand_as(target)[keep]
    is_identity = torch.tensor([e["kind"] in CE_KINDS for e in group], device=device)  # "identity" = any CE row
    tok_identity = is_identity[owner]
    ht = None
    if bool((~is_identity).any()):
        h.use_teacher()
        with torch.no_grad():
            ht = model.model(input_ids=ids, use_cache=False).last_hidden_state[:, :-1][keep]
    h.use_student()
    hs = model.model(input_ids=ids, use_cache=False).last_hidden_state[:, :-1][keep]
    per_token = torch.zeros(hs.shape[0], device=device, dtype=torch.float32)
    if bool(tok_identity.any()):
        idx = tok_identity.nonzero(as_tuple=True)[0]
        logits = model.logit_softcap(model.lm_head(hs[idx]).float())
        per_token = per_token.index_put((idx,), F.cross_entropy(logits, target[keep][idx], reduction="none"))
    if bool((~tok_identity).any()):
        idx = (~tok_identity).nonzero(as_tuple=True)[0]
        per_token = per_token.index_put((idx,), kl_per_token(model, ht[idx], hs[idx]))
    sums = torch.zeros(len(group), device=device, dtype=per_token.dtype).index_add(0, owner, per_token)
    return sums / keep.sum(dim=1)


@torch.no_grad()
def eval_kl(h: Healer, examples: list[dict], device: torch.device, pad_id: int, mb_tokens: int, mb_max: int) -> float:
    """Mean per-sequence KL(original || student) on held-out replay sequences (no gradient, same micro-batching)."""
    was_training = h.model.training
    h.model.eval()
    values: list[float] = []
    for batch in tl.micro_batches(examples, mb_tokens, mb_max):
        values += [float(v) for v in mixed_losses(h, batch, device, pad_id, raw=True)]
    h.model.train(was_training)
    return sum(values) / max(1, len(values))


@dataclass
class Plan:
    lr: float = 2e-4
    epochs: float = 2.0
    accum: int = 16
    mb_tokens: int = 6144
    mb_max: int = 16
    budget_min: float = 0.0
    eval_every: int = 40
    save_every: int = 10
    seed: int = 7
    kl_weight: float = 1.0
    ce_weight: float = 1.0
    kl_weight_harmful: float | None = None  # None: refusal-shaped replay rows get kl_weight (v4 behaviour)
    harm_kl_tag: str = "refusal"  # a replay row whose category contains this tag is refusal-shaped


def save_state(path, opt_step: int, micro: int, optimizer, params, order, rng) -> None:
    """Optimizer + position + RNG state, so a killed run resumes instead of restarting. Written atomically."""
    tmp = Path(str(path) + ".tmp")
    torch.save({"opt_step": opt_step, "micro": micro,
                "optimizer": optimizer.state_dict(),
                "params": [p.detach().cpu() for p in params],
                "order": order, "rng": rng.getstate()}, tmp)
    tmp.replace(path)


def load_state(path, optimizer, params) -> tuple[int, int, list, tuple | None]:
    """Restore optimizer momentum, LoRA weights, the pending data order and the RNG. Returns (opt_step, micro, order, rng_state)."""
    path = Path(path)
    if not path.exists():
        return 0, 0, [], None
    state = torch.load(path, map_location="cpu", weights_only=False)
    with torch.no_grad():
        for p, saved in zip(params, state["params"]):
            p.copy_(saved.to(p.device))
    optimizer.load_state_dict(state["optimizer"])
    return int(state["opt_step"]), int(state["micro"]), list(state.get("order") or []), state.get("rng")


def train_loop(h: Healer, examples: list[dict], hold: list[dict], plan: Plan, device: torch.device, pad_id: int,
               save, log=print, resume_from=None) -> dict:
    """AdamW over the LoRA tensors. `save(step, partial)` is called to checkpoint; returns the curve and held-out KL.

    When `resume_from` names an existing state file, the optimizer and LoRA weights are restored and training continues from
    that step, so an interrupted run costs only the steps since the last checkpoint."""
    params = [p for w in h.wrapped for p in (w.lora_a, w.lora_b)]
    optimizer = torch.optim.AdamW(params, lr=plan.lr, betas=(0.9, 0.999), weight_decay=0.0)
    rng = random.Random(plan.seed)
    n = len(examples)
    total_micro = int(plan.epochs * n)
    kl_curve: list[tuple[int, float]] = []
    if hold:
        kl_curve.append((0, eval_kl(h, hold, device, pad_id, plan.mb_tokens, plan.mb_max)))
        log(f"held-out KL(original || student) at step 0: {kl_curve[0][1]:.4f}", flush=True)
    h.model.train()
    order: list[int] = []
    micro, opt_step, start = 0, 0, time.time()
    if resume_from is not None:
        resumed_step, resumed_micro, resumed_order, resumed_rng = load_state(resume_from, optimizer, params)
        if resumed_step:
            opt_step, micro, order = resumed_step, resumed_micro, resumed_order
            if resumed_rng is not None:
                rng.setstate(resumed_rng)  # exact continuation: the stored shuffle order, not a guess at it
            log(f"RESUMED from {resume_from} at step {opt_step} ({micro} sequences, {len(order)} queued)", flush=True)
    while micro < total_micro:
        if len(order) < plan.accum:
            fresh = list(range(n))
            rng.shuffle(fresh)
            order = fresh + order
        group = [examples[order.pop()] for _ in range(min(plan.accum, total_micro - micro))]
        total_opt = max(1, math.ceil(total_micro / plan.accum))
        for param_group in optimizer.param_groups:
            param_group["lr"] = tl.lr_at(opt_step, total_opt, plan.lr, max(2, int(0.05 * total_opt)))
        step_losses: list[tuple[str, float]] = []
        for batch in tl.micro_batches(group, plan.mb_tokens, plan.mb_max):
            raw = mixed_losses(h, batch, device, pad_id, raw=True)
            weighted = raw * kind_weights(batch, device, plan.kl_weight, plan.ce_weight,
                                          plan.kl_weight_harmful, plan.harm_kl_tag)
            (weighted.sum() / len(group)).backward()
            step_losses += [(e["kind"], float(v.detach())) for e, v in zip(batch, raw)]
        if not all(math.isfinite(v) for _, v in step_losses):
            raise SystemExit("loss is not finite")
        micro += len(group)
        grad = float(torch.nn.utils.clip_grad_norm_(params, 1.0))
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        opt_step += 1
        elapsed = time.time() - start
        per_micro = elapsed / micro
        if plan.budget_min and micro >= 2 * plan.accum and per_micro * total_micro > plan.budget_min * 60:
            total_micro = max(micro + plan.accum, int(plan.budget_min * 60 / per_micro))
        mean = {k: sum(v for kk, v in step_losses if kk == k) / max(1, sum(1 for kk, _ in step_losses if kk == k)) for k in KINDS}
        present = {k for k, _ in step_losses}
        parts = " ".join(f"{k} {'KL' if k in KL_KINDS else 'CE'} {mean[k]:.4f}" for k in KINDS if k in present)
        log(f"step {opt_step}/{max(1, math.ceil(total_micro / plan.accum))} seqs {micro}/{total_micro} {parts} "
            f"grad {grad:.2f} lr {optimizer.param_groups[0]['lr']:.2e} "
            f"{per_micro:.2f}s/seq elapsed {elapsed / 60:.1f}m", flush=True)
        if hold and plan.eval_every and opt_step % plan.eval_every == 0:
            kl_curve.append((opt_step, eval_kl(h, hold, device, pad_id, plan.mb_tokens, plan.mb_max)))
            log(f"held-out KL at step {opt_step}: {kl_curve[-1][1]:.4f}", flush=True)
            h.model.train()
        if plan.save_every and opt_step % plan.save_every == 0:
            save(opt_step, True)
            if resume_from is not None:
                save_state(resume_from, opt_step, micro, optimizer, params, order, rng)
    if hold:
        kl_curve.append((opt_step, eval_kl(h, hold, device, pad_id, plan.mb_tokens, plan.mb_max)))
        log(f"held-out KL at the end (step {opt_step}): {kl_curve[-1][1]:.4f}", flush=True)
    return {"optimizer_steps": opt_step, "sequences_seen": micro, "train_seconds": round(time.time() - start), "kl_curve": kl_curve}
