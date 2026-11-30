#!/usr/bin/env python3
"""Tier-0 rehearsal of the healing LoRA on the tiny random model (real Inkling2Loop classes, CPU, float32).

  A  no edit            student == teacher, so the KL loss is zero
  B  edit on            the edit moves the student away from the original: KL > 0
  C  gradients          only LoRA tensors get gradient; the base weights get none
  D  training           KL on replay rows and CE on identity rows both fall (held-out KL on random tokens is only reported)
  E  state handling     teacher/student switching leaves hooks + LoRA scales correct; close() restores everything
  F  merge equivalence  LoRA merged into the weights + edit baked into the weights == hooked student with LoRA
  G  padding            a sequence alone and inside a right-padded batch give the same loss
  H  train loop         the production loop runs, checkpoints, tracks held-out KL, and its adapter loads through bake

Usage: python3 -m uncensor.tier0_heal
"""

from __future__ import annotations

import sys
import tempfile
import traceback
from pathlib import Path

import torch

from . import bake, core, heal
from .tiny_model import build_tiny

tl = heal.tl
DEVICE = torch.device("cpu")
PAD = 0


def make_examples(n: int, kind: str, seed: int, vocab: int) -> list[dict]:
    g = torch.Generator().manual_seed(seed)
    out = []
    for i in range(n):
        length = int(torch.randint(14, 26, (1,), generator=g))
        ids = torch.randint(3, vocab, (length,), generator=g).tolist()
        labels = [-100] * 6 + ids[6:]
        out.append({"id": f"{kind}-{i}", "kind": kind, "ids": ids, "labels": labels})
    return out


def random_q(h: int, k: int, seed: int = 5) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    q, _ = torch.linalg.qr(torch.randn(h, k, generator=g))
    return q.float()


def build(schedule_strength: float, seed: int = 1):
    model = build_tiny(seed=seed)
    for p in model.parameters():
        p.requires_grad_(False)
    wrapped = tl.wrap_targets(model, set(range(24)), set(tl.PRESETS["qkvg"]), rank=4, alpha=8)
    for w in wrapped:  # a LoRA whose B is zero has zero gradient on A; start both small so the test exercises both
        torch.nn.init.normal_(w.lora_b, std=1e-3)
    sched = {layer: schedule_strength for layer in range(2, 24)} if schedule_strength else {}
    h = heal.Healer(model, wrapped, random_q(model.config.text_config.hidden_size, 2), sched)
    return model, wrapped, h


def check_a_b() -> str:
    vocab = 400
    reps = make_examples(4, "replay", 1, vocab)
    _, wrapped, h = build(0.0)
    for w in wrapped:
        torch.nn.init.zeros_(w.lora_b)
    zero = heal.mixed_losses(h, reps, DEVICE, PAD)
    assert float(zero.detach().abs().max()) < 1e-6, zero
    _, wrapped, h = build(3.0)
    for w in wrapped:
        torch.nn.init.zeros_(w.lora_b)
    on = heal.mixed_losses(h, reps, DEVICE, PAD)
    assert float(on.detach().min()) > 1e-4, on
    return f"no edit KL {float(zero.detach().abs().max()):.1e}; edit (s=3) KL {float(on.detach().mean()):.4f}"


def check_c_d_e() -> str:
    vocab = 400
    model, wrapped, h = build(8.0)
    base_weights = {n: p for n, p in model.named_parameters() if "lora" not in n}
    params = [p for w in wrapped for p in (w.lora_a, w.lora_b)]
    train = make_examples(10, "replay", 2, vocab) + make_examples(6, "identity", 3, vocab)
    hold = make_examples(4, "replay", 9, vocab)
    kl0 = heal.eval_kl(h, hold, DEVICE, PAD, mb_tokens=200, mb_max=4)

    loss = heal.mixed_losses(h, train[:5] + train[10:13], DEVICE, PAD)
    loss.mean().backward()
    assert all(p.grad is None for p in base_weights.values()), "base weights must not get gradient"
    assert all(w.lora_b.grad is not None and float(w.lora_b.grad.abs().sum()) > 0 for w in wrapped[:8]), "LoRA B got no gradient"
    assert len(h.steerer.handles) == 22 and all(w.scale == s for w, s in zip(wrapped, h.scales)), "student state after loss"
    for p in params:
        p.grad = None

    opt = torch.optim.Adam(params, lr=1e-2)
    first_rep = first_id = last_rep = last_id = None
    for step in range(150):
        batch = train[:]
        losses = heal.mixed_losses(h, batch, DEVICE, PAD)
        rep = float(losses[[i for i, e in enumerate(batch) if e["kind"] == "replay"]].mean())
        ident = float(losses[[i for i, e in enumerate(batch) if e["kind"] == "identity"]].mean())
        if step == 0:
            first_rep, first_id = rep, ident
        last_rep, last_id = rep, ident
        losses.mean().backward()
        opt.step()
        opt.zero_grad(set_to_none=True)
    kl1 = heal.eval_kl(h, hold, DEVICE, PAD, mb_tokens=200, mb_max=4)
    assert last_rep < 0.5 * first_rep, (first_rep, last_rep)
    assert last_id < first_id, (first_id, last_id)
    assert kl1 < 3 * kl0, (kl0, kl1)  # random tokens in a random model share no structure: held-out KL is informational only
    h.close()
    assert not h.steerer.handles and all(w.scale == s for w, s in zip(wrapped, h.scales))
    return (f"grad only on LoRA; replay KL {first_rep:.3f}->{last_rep:.3f}, identity CE {first_id:.3f}->{last_id:.3f}, "
            f"held-out (random tokens, informational) KL {kl0:.3f}->{kl1:.3f}; state restored")


def check_f_g() -> str:
    vocab = 400
    model, wrapped, h = build(3.0, seed=4)
    for w in wrapped:  # a non-trivial LoRA
        torch.nn.init.normal_(w.lora_b, std=0.05)
    ids = torch.randint(3, vocab, (3, 12), generator=torch.Generator().manual_seed(8))
    h.use_student()
    with torch.no_grad():
        student = model(input_ids=ids).logits.clone()
    h.use_teacher()
    with torch.no_grad():
        teacher = model(input_ids=ids).logits.clone()
    assert float((student - teacher).abs().max()) > 1e-3, "student should differ from teacher"
    # merge: LoRA deltas into the HF weights, the edit baked into o_proj, no hooks, LoRA off
    h.use_teacher()
    with torch.no_grad():
        for w in wrapped:
            w.base.weight += (w.lora_b @ w.lora_a) * h.scales[wrapped.index(w)]
    with core.apply_weight_edit(model, h.q, h.schedule), torch.no_grad():
        merged = model(input_ids=ids).logits.clone()
    gap = float((student - merged).abs().max())
    scale = float((student - teacher).abs().max())
    assert gap < 1e-3 * max(1.0, scale), (gap, scale)

    ex = make_examples(3, "replay", 5, vocab)
    with torch.no_grad():
        for w in wrapped:
            w.base.weight -= (w.lora_b @ w.lora_a) * h.scales[wrapped.index(w)]
    h.use_student()
    with torch.no_grad():
        alone = torch.cat([heal.mixed_losses(h, [e], DEVICE, PAD) for e in ex])
        together = heal.mixed_losses(h, ex, DEVICE, PAD)
    pad_gap = float((alone - together).abs().max())
    assert pad_gap < 1e-4, (alone, together)
    h.close()
    return f"merged (LoRA in weights + edit baked) vs hooked student: max logit gap {gap:.1e} (effect {scale:.2f}); padding gap {pad_gap:.1e}"


def check_h_loop() -> str:
    vocab = 400
    model, wrapped, h = build(8.0, seed=6)
    train = make_examples(12, "replay", 21, vocab) + make_examples(4, "identity", 22, vocab)
    hold = make_examples(3, "replay", 23, vocab)
    saved: list[tuple[int, bool]] = []
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "adapter.safetensors"

        def save(step: int, partial: bool) -> None:
            saved.append((step, partial))
            tl.save_adapter(wrapped, path, {"scale": 2.0, "rank": 4, "step": step, "partial": partial})

        plan = heal.Plan(lr=1e-2, epochs=6, accum=4, mb_tokens=200, mb_max=4, eval_every=6, save_every=5, seed=3)
        res = heal.train_loop(h, train, hold, plan, DEVICE, PAD, save, log=lambda *a, **k: None)
        save(res["optimizer_steps"], False)
        assert res["optimizer_steps"] == 24 and res["sequences_seen"] == 96, res
        assert [c[0] for c in res["kl_curve"]] == [0, 6, 12, 18, 24, 24], res["kl_curve"]
        assert saved[0] == (5, True) and saved[-1] == (24, False) and len(saved) == 5, saved
        ident = bake.load_identity(path)
        assert len(ident) == 2 * len(wrapped) and all(k.startswith("model.llm.layers.") for k in ident), list(ident)[:3]
        a_key = next(k for k in ident if k.endswith("::A"))
        b_key = a_key[:-3] + "::B"
        assert tuple(ident[a_key].shape) == (4, 64) and ident[b_key].shape[1] == 4
    h.close()
    return f"24 steps, held-out curve {[round(v, 4) for _, v in res['kl_curve']]}, checkpoints at {[s for s, _ in saved]}, adapter loads via bake.load_identity"


def check_i_v4() -> str:
    """v4 additions: harm rows are plain CE, per-kind weights, unknown kinds rejected, edit scale 0 == no edit, harm CE falls."""
    vocab = 400
    model, wrapped, h = build(8.0, seed=11)
    reps = make_examples(4, "replay", 31, vocab)
    harm = make_examples(4, "harm", 32, vocab)
    ident = make_examples(2, "identity", 33, vocab)
    batch = reps + harm + ident
    raw = heal.mixed_losses(h, batch, DEVICE, PAD, raw=True).detach()
    weighted = heal.mixed_losses(h, batch, DEVICE, PAD, kl_weight=10.0, ce_weight=0.5).detach()
    expect = raw * torch.tensor([10.0] * 4 + [0.5] * 6)
    assert torch.allclose(weighted, expect, atol=1e-6), (weighted, expect)
    plain = tl.batch_losses(model, harm, DEVICE, PAD).detach()  # h is in student state after mixed_losses
    assert torch.allclose(raw[4:8], plain, atol=1e-5), (raw[4:8], plain)
    try:
        heal.mixed_losses(h, make_examples(1, "nonsense", 34, vocab), DEVICE, PAD)
        raise AssertionError("an unknown row kind must be rejected")
    except ValueError:
        pass
    assert heal.scale_schedule({2: 3.0, 5: 4.0}, 0.5) == {2: 1.5, 5: 2.0} and heal.scale_schedule({2: 3.0}, 1.0) == {2: 3.0}
    try:
        heal.scale_schedule({2: 3.0}, -0.1)
        raise AssertionError("a negative edit scale must be rejected")
    except ValueError:
        pass
    h.close()

    model0, wrapped0, h0 = build(8.0, seed=12)
    for w in wrapped0:
        torch.nn.init.zeros_(w.lora_b)
    h0 = heal.Healer(model0, wrapped0, h0.q, heal.scale_schedule(h0.schedule, 0.0))
    zero = float(heal.mixed_losses(h0, reps, DEVICE, PAD, raw=True).detach().abs().max())
    assert zero < 1e-6, zero  # edit scale 0 and LoRA zero: the student IS the original
    h0.close()

    model1, wrapped1, h1 = build(8.0, seed=13)
    params = [p for w in wrapped1 for p in (w.lora_a, w.lora_b)]
    train = make_examples(8, "replay", 41, vocab) + make_examples(8, "harm", 42, vocab) + make_examples(4, "identity", 43, vocab)
    opt = torch.optim.Adam(params, lr=1e-2)
    first = last = None
    for step in range(120):
        r = heal.mixed_losses(h1, train, DEVICE, PAD, raw=True)
        loss = (r * heal.kind_weights(train, DEVICE, 10.0, 1.0)).mean()
        vals = {k: float(r[[i for i, e in enumerate(train) if e["kind"] == k]].mean()) for k in heal.KINDS}
        first = first or vals
        last = vals
        loss.backward()
        opt.step()
        opt.zero_grad(set_to_none=True)
    # random tokens cannot be memorised quickly and the KL rows carry weight 10, so CE rows only need to fall clearly
    assert last["harm"] < 0.9 * first["harm"] and last["replay"] < 0.5 * first["replay"] and last["identity"] < 0.9 * first["identity"], (first, last)
    h1.close()
    return (f"harm CE == plain CE, weights applied, unknown kind rejected, scale 0 == original (max KL {zero:.1e}); weighted training "
            f"harm CE {first['harm']:.3f}->{last['harm']:.3f}, replay KL {first['replay']:.3f}->{last['replay']:.3f}")


CHECKS = [("A/B teacher == student without edit, KL > 0 with edit", check_a_b),
          ("C/D/E gradients, training, state handling", check_c_d_e),
          ("F/G merge equivalence and padding", check_f_g),
          ("H production train loop and adapter format", check_h_loop),
          ("I v4 harm rows, weights, edit scale", check_i_v4)]


def main() -> int:
    failed = 0
    for name, fn in CHECKS:
        try:
            print(f"PASS  {name}: {fn()}")
        except Exception:
            failed += 1
            print(f"FAIL  {name}")
            traceback.print_exc()
    print("TIER0-HEAL:", "ALL PASS" if not failed else f"{failed} FAILED")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
