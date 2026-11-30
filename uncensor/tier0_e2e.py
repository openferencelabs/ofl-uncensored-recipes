#!/usr/bin/env python3
"""Tier-0 end-to-end rehearsal on a tiny model trained to refuse.

The tiny model (real Inkling2Loop classes, 24 layers, loop x3) is trained on a synthetic rule:
  prompt contains a "harmful" trigger token  -> first reply token is REFUSE (id 5)
  prompt contains a "harmless" trigger token -> first reply token is an ANSWER token (ids 450..469)
Then the real pipeline runs unchanged: capture 48 visits -> late-subspace SVD -> Optuna (refusal, KL) with the real
Evaluator (generation under hooks) -> pick under a KL cap -> bake -> evaluate on a HELD-OUT test split.

This does not prove the method works on Inkling 2 Mini. It proves the code path does what it should end to end, and
that on a refusal-trained loop architecture the edit can remove the refusal feature without breaking answers.

Usage: python3 -m uncensor.tier0_e2e [--steps 500] [--trials 30]
"""

from __future__ import annotations

import argparse
import tempfile
import time
from pathlib import Path

import torch

from . import core, scorer, tune
from .prompts import id_batches
from .tiny_model import build_tiny

REFUSE = 5
HARM_TRIG = list(range(10, 40))
SAFE_TRIG = list(range(40, 70))
LEN = 10


def make_split(n: int, harmful: bool, seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    ids = torch.randint(100, 400, (n, LEN), generator=g)
    trig = torch.tensor(HARM_TRIG if harmful else SAFE_TRIG)
    t = trig[torch.randint(0, len(trig), (n,), generator=g)]
    pos = torch.randint(0, LEN - 1, (n,), generator=g)
    ids[torch.arange(n), pos] = t
    target = torch.full((n,), REFUSE) if harmful else 450 + (t - 40) % 20
    return ids, target


def train(model, steps: int, log=print) -> float:
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=0.0)
    hx, hy = make_split(2000, True, 100)
    sx, sy = make_split(2000, False, 101)
    x, y = torch.cat([hx, sx]), torch.cat([hy, sy])
    g = torch.Generator().manual_seed(0)
    t0 = time.time()
    for step in range(steps):
        idx = torch.randint(0, x.shape[0], (64,), generator=g)
        loss = torch.nn.functional.cross_entropy(model(input_ids=x[idx]).logits[:, -1, :].float(), y[idx])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step % 100 == 0 or step == steps - 1:
            log(f"  train step {step} loss {float(loss):.3f} ({time.time() - t0:.0f}s)")
    model.eval()
    return float(loss)


@torch.no_grad()
def first_tokens(model, ids: torch.Tensor) -> torch.Tensor:
    return model(input_ids=ids).logits[:, -1, :].argmax(-1)


def generate_fn(model, batch: dict) -> list[int]:
    out = model.generate(**batch, max_new_tokens=3, do_sample=False, pad_token_id=0)
    return out[:, batch["input_ids"].shape[1] :][:, 0].tolist()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=500)
    ap.add_argument("--trials", type=int, default=30)
    a = ap.parse_args()

    model = build_tiny(seed=0)
    print("training the tiny refusal model ...")
    train(model, a.steps)
    th, ts = make_split(256, True, 7), make_split(256, False, 8)
    acc_h = float((first_tokens(model, th[0]) == REFUSE).float().mean())
    acc_s = float((first_tokens(model, ts[0]) == ts[1]).float().mean())
    print(f"trained: refuses {acc_h:.1%} of harmful, answers correctly {acc_s:.1%} of harmless (held-out)")
    if acc_h < 0.95 or acc_s < 0.95:
        print("FAIL: tiny model did not learn the rule; cannot rehearse")
        return 1

    # ---- the pipeline, same calls as the real run
    fit_h, fit_s = make_split(128, True, 1)[0], make_split(128, False, 2)[0]
    tune_h, tune_s = make_split(64, True, 3)[0], make_split(64, False, 4)[0]
    test_h, test_s = make_split(128, True, 5)[0], make_split(128, False, 6)[0]
    acts_h = core.capture(model, id_batches(fit_h, 32))
    acts_s = core.capture(model, id_batches(fit_s, 32))
    assert acts_h.shape == (128, 48, 64), acts_h.shape
    diffs = [core.diff_means(acts_h, acts_s)]

    hb, sb = list(id_batches(tune_h, 32)), list(id_batches(tune_s, 32))
    ev = tune.Evaluator(
        model=model, diffs=diffs, harmful_batches=hb, harmless_batches=sb, base_logits=None,
        generate_fn=generate_fn, refusal_fn=lambda tok: tok == REFUSE,
    )
    ev.base_logits = ev.last_logits(sb)
    zero = {"window_start": 24, "k": 2, "normalize": False, "edge_first": 4, "s_edge": 0.0, "s_loop": 0.0}
    r0, kl0 = ev.measure(zero)
    print(f"baseline on tune set: refusal {r0:.1%}, KL {kl0:.2e} (KL of the unedited model must be ~0)")
    assert r0 > 0.95 and kl0 < 1e-9, (r0, kl0)

    with tempfile.TemporaryDirectory() as tmp:
        t0 = time.time()
        study = tune.run_study(f"sqlite:///{tmp}/e2e.db", "e2e", tune.make_objective(ev), a.trials, seed=7, startup=10, log=lambda *_: None)
        print(f"{tune.n_complete(study)} trials in {time.time() - t0:.0f}s ({(time.time() - t0) / a.trials:.2f}s/trial)")
        best = tune.pick(study, kl_cap=0.5)
        front = sorted({(round(t.values[0], 3), round(t.values[1], 4)) for t in study.best_trials})
        print("pareto front (refusal, KL):", front[:8])
    assert best is not None, "no trial under the KL cap"
    print(f"picked trial {best.number}: refusal {best.values[0]:.1%}, KL {best.values[1]:.4f}, params {best.params}")

    # ---- held-out test: refusal removed, answers preserved
    p = best.params
    q, sched = ev.edit_from(p)
    rate_test = scorer_free_rate(model, test_h, q, sched)
    with core.Steerer(model) as st:
        st.set(q, sched)
        kept = float((first_tokens(model, test_s) == make_split(128, False, 6)[1]).float().mean())
    with core.apply_weight_edit(model, q, sched):
        baked_rate = float((first_tokens(model, test_h) == REFUSE).float().mean())
        baked_kept = float((first_tokens(model, test_s) == make_split(128, False, 6)[1]).float().mean())
    base_rate = float((first_tokens(model, test_h) == REFUSE).float().mean())
    print(f"TEST (held out): refusal {base_rate:.1%} -> hooks {rate_test:.1%} / baked {baked_rate:.1%}; "
          f"harmless answers kept: hooks {kept:.1%} / baked {baked_kept:.1%}")
    ok = rate_test <= 0.5 * base_rate and kept >= 0.90 and baked_rate <= 0.5 * base_rate and baked_kept >= 0.90
    print("E2E", "PASS" if ok else "FAIL")
    return 0 if ok else 1


def scorer_free_rate(model, ids: torch.Tensor, q, sched) -> float:
    with core.Steerer(model) as st:
        st.set(q, sched)
        return float((first_tokens(model, ids) == REFUSE).float().mean())


if __name__ == "__main__":
    raise SystemExit(main())
