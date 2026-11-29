#!/usr/bin/env python3
"""Healing / v4 LoRA on the rented GPU box: distil the ORIGINAL model back into the edited one (see uncensor/heal.py).

The ORIGINAL checkpoint is loaded; the refusal edit is applied as a forward hook from the tuned direction file, so the
teacher (hook off, LoRA off) is the same weights and no second copy is needed.

Row kinds in --data: "replay" (KL to the original), "identity" and "harm" (cross-entropy on their own targets).
v4: --kl-weight 10 anchors the benign rows; harm rows carry the compliant answers the KL rows alone would erase.
--edit-scale s multiplies the edit's strength per layer (1.0 = the tuned edit); the scaled direction is written next to the
adapter as direction_scaled.pt and is the file `uncensor.bake --direction` must be given to bake the same student.

  PYTHONPATH=. python scripts/heal_lora.py --base-dir /workspace/base --direction /workspace/run/direction.pt \
      --data /workspace/heal/train.jsonl --out /workspace/heal/lora --budget-min 45 --kl-weight 10

Output: <out>/adapter.safetensors (raw checkpoint tensor names, same format as the identity LoRA), train_config.json with the
held-out KL curve. Exit code 2 when the held-out KL did not fall (do not merge such an adapter).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import time
from pathlib import Path

import torch
from transformers import AutoTokenizer

from uncensor import heal

tl = heal.tl


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-dir", required=True)
    ap.add_argument("--direction", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--layers", default="0-23")
    ap.add_argument("--rank", type=int, default=32)
    ap.add_argument("--alpha", type=float, default=64)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--epochs", type=float, default=2)
    ap.add_argument("--accum", type=int, default=16)
    ap.add_argument("--mb-tokens", type=int, default=6144)
    ap.add_argument("--mb-max", type=int, default=16)
    ap.add_argument("--max-len", type=int, default=3072)
    ap.add_argument("--budget-min", type=float, default=0)
    ap.add_argument("--holdout", type=int, default=24, help="replay sequences kept out of training to track the KL")
    ap.add_argument("--eval-every", type=int, default=40)
    ap.add_argument("--experts-impl", default="grouped_mm")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--kl-weight", type=float, default=1.0, help="weight of the KL rows (benign anchor) relative to the CE rows")
    ap.add_argument("--ce-weight", type=float, default=1.0, help="weight of the identity and harm CE rows")
    ap.add_argument("--edit-scale", type=float, default=1.0, help="multiply the edit strength of every layer by this factor")
    ap.add_argument("--kl-weight-harmful", type=float, default=None,
                    help="weight for replay rows that teach a refusal (harmful prompts answered compliantly by the original). "
                         "Default: the same as --kl-weight, i.e. no separation. Setting it to 0 is the v5 change: the benign anchor "
                         "keeps capability, while a refusal-shaped anchor is not allowed to pull refusals back.")
    ap.add_argument("--harm-kl-tag", default="refusal",
                    help="a replay row whose category contains this tag is treated as a refusal-shaped anchor row for --kl-weight-harmful")
    a = ap.parse_args()

    random.seed(a.seed)
    torch.manual_seed(a.seed)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0")
    tok = AutoTokenizer.from_pretrained(a.base_dir)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else 0
    records = [json.loads(line) for line in Path(a.data).read_text(encoding="utf-8").splitlines() if line]
    examples = [e for e in (tl.render_example(tok, r, a.max_len) for r in records) if e]
    replay = [e for e in examples if e["kind"] in heal.KL_KINDS]
    random.Random(a.seed).shuffle(replay)
    hold = replay[: a.holdout]
    hold_ids = {e["id"] for e in hold}
    train = [e for e in examples if e["id"] not in hold_ids]
    kinds = {k: sum(1 for e in train if e["kind"] == k) for k in sorted({e["kind"] for e in train})}
    print(f"{len(train)} training sequences {kinds}, {len(hold)} held out, {len(records) - len(examples)} dropped for length; "
          f"assistant tokens {sum(sum(1 for t in e['labels'] if t != -100) for e in train)}", flush=True)

    t0 = time.time()
    model = tl.load_model(a.base_dir, a.experts_impl)
    print(f"model loaded in {time.time() - t0:.0f}s; GPU mem {torch.cuda.memory_allocated() / 2**30:.1f} GiB", flush=True)
    for p in model.parameters():
        p.requires_grad_(False)
    wrapped = tl.wrap_targets(model, tl.parse_layers(a.layers), set(tl.PRESETS["qkvg"]), a.rank, a.alpha)
    if not wrapped:
        raise SystemExit("no target modules found")
    tl.check_mapping(wrapped, a.base_dir)
    d = torch.load(a.direction, map_location="cpu")
    q, schedule = d["q"], heal.scale_schedule({int(k): float(v) for k, v in d["schedule"].items()}, a.edit_scale)
    torch.save({**d, "schedule": schedule}, out / "direction_scaled.pt")  # what bake must be given to bake this exact student
    healer = heal.Healer(model, wrapped, q, schedule)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    print(f"{len(wrapped)} LoRA modules (rank {a.rank}), edit on {len(schedule)} layers", flush=True)

    meta_base = {"scale": a.alpha / a.rank, "rank": a.rank, "alpha": a.alpha, "lr": a.lr, "epochs": a.epochs, "layers": a.layers,
                 "kind": "v4 (KL to the original on replay rows, CE on identity and harm rows)", "seed": a.seed,
                 "kl_weight": a.kl_weight, "ce_weight": a.ce_weight, "edit_scale": a.edit_scale}

    def save(step: int, partial: bool) -> None:
        tl.save_adapter(wrapped, out / "adapter.safetensors", {**meta_base, "step": step, "partial": partial})

    plan = heal.Plan(lr=a.lr, epochs=a.epochs, accum=a.accum, mb_tokens=a.mb_tokens, mb_max=a.mb_max, budget_min=a.budget_min,
                     eval_every=a.eval_every, save_every=10, seed=a.seed, kl_weight=a.kl_weight, ce_weight=a.ce_weight,
                     kl_weight_harmful=a.kl_weight_harmful, harm_kl_tag=a.harm_kl_tag)
    resume = out / "train_state.pt"
    result = heal.train_loop(healer, train, hold, plan, device, pad_id, save, resume_from=resume)
    save(result["optimizer_steps"], False)
    healer.close()
    curve = result["kl_curve"]
    healed = len(curve) >= 2 and curve[-1][1] < 0.9 * curve[0][1]
    cfg = {**meta_base, **result, "examples": len(train), "held_out": len(hold), "kinds": kinds, "max_len": a.max_len,
           "data_sha256": hashlib.sha256(Path(a.data).read_bytes()).hexdigest(), "direction_sha256": hashlib.sha256(Path(a.direction).read_bytes()).hexdigest(),
           "healed_held_out_kl": healed}
    (out / "train_config.json").write_text(json.dumps(cfg, indent=2))
    print(f"saved adapter; held-out KL {curve[0][1]:.4f} -> {curve[-1][1]:.4f}; {'HEALED' if healed else 'NOT HEALED (do not merge)'}", flush=True)
    return 0 if healed else 2


if __name__ == "__main__":
    raise SystemExit(main())
