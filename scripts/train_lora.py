#!/usr/bin/env python3
"""Identity LoRA for OFL 26B (Inkling-2-Mini-Uncensored base). Runs on the rented GPU box.

* Context distillation: train.jsonl holds answers the model itself produced WITH an identity prompt; here they are
  trained WITHOUT it, so the behaviour moves into the weights.
* LoRA on the non-expert BF16 attention input projections of the NON-loop layers only. Loop layers are shared across
  3 passes and `wo_ud` carries the abliteration edit, so neither is touched.
* The adapter is saved under raw CHECKPOINT tensor names (`model.llm.layers.N.attn.wq_du.weight::A/B`), so merge_raw.py
  patches the BF16 bytes of the original checkpoint with no translation step. A numeric mapping check (HF weight ==
  raw tensor, bit for bit) runs before training and aborts on any mismatch.
* Loss is averaged per sequence over the final assistant turn only (reasoning + answer + end token).
* Sequences are right-padded into micro-batches. That is exact for this model: attention, the short convolutions, the
  router and every gate are causal or per-token, so padding after the real tokens cannot change them
  (`--check-padding` proves it numerically).

Spike (Gate A):   --max-micro-steps 12 --overfit 4 --lr 3e-4
Padding check:    --check-padding
Full run:         --epochs 2 --budget-min 25
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import re
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
import transformers
from safetensors import safe_open
from safetensors.torch import save_file
from transformers import AutoModelForCausalLM, AutoTokenizer

SHARD = "model-00001-of-00001.safetensors"
# HF module path under `self_attn` -> raw checkpoint tensor stem under `model.llm.layers.N.attn`
TARGETS = {
    "q_proj.linear": "wq_du",
    "k_proj.linear": "wk_dv",
    "v_proj.linear": "wv_dv",
    "o_proj.gate_proj": "gate_attn",
}
PRESETS = {"qkv": ["q_proj.linear", "k_proj.linear", "v_proj.linear"], "qkvg": list(TARGETS)}
MODULE_RE = re.compile(r"\.layers\.(\d+)\.self_attn\.(" + "|".join(re.escape(t) for t in TARGETS) + r")$")
DEFAULT_LAYERS = "0-5,18-23"


def parse_layers(spec: str) -> set[int]:
    layers: set[int] = set()
    for part in spec.split(","):
        low, _, high = part.partition("-")
        layers.update(range(int(low), int(high or low) + 1))
    return layers


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, rank: int, alpha: float, ckpt_name: str):
        super().__init__()
        self.base = base
        self.scale = alpha / rank
        self.ckpt_name = ckpt_name
        device = base.weight.device
        self.lora_a = nn.Parameter(torch.empty(rank, base.in_features, device=device, dtype=torch.float32))
        self.lora_b = nn.Parameter(torch.zeros(base.out_features, rank, device=device, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        update = F.linear(F.linear(x.float(), self.lora_a), self.lora_b) * self.scale
        return out + update.to(out.dtype)


def load_model(base_dir: str, experts_impl: str):
    kwargs = {"dtype": torch.bfloat16, "device_map": {"": 0}}
    if experts_impl != "default":
        kwargs["experts_implementation"] = experts_impl
    try:
        return AutoModelForCausalLM.from_pretrained(base_dir, **kwargs)
    except ValueError as error:
        if "Unrecognized configuration class" not in str(error):
            raise
        return transformers.Inkling2LoopForConditionalGeneration.from_pretrained(base_dir, **kwargs)


def wrap_targets(model: nn.Module, layers: set[int], kinds: set[str], rank: int, alpha: float) -> list[LoRALinear]:
    wrapped: list[LoRALinear] = []
    for name, module in list(model.named_modules()):
        match = MODULE_RE.search(name)
        if not match or not isinstance(module, nn.Linear) or re.search(r"visual|vision|image", name):
            continue
        layer, kind = int(match.group(1)), match.group(2)
        if layer not in layers or kind not in kinds:
            continue
        parent_name, _, child = name.rpartition(".")
        lora = LoRALinear(module, rank, alpha, f"model.llm.layers.{layer}.attn.{TARGETS[kind]}.weight")
        setattr(model.get_submodule(parent_name), child, lora)
        wrapped.append(lora)
    return wrapped


def check_mapping(wrapped: list[LoRALinear], base_dir: str) -> None:
    """HF weight must equal the raw checkpoint tensor bit for bit, or raw merging would edit the wrong thing."""
    bad: list[str] = []
    with safe_open(str(Path(base_dir) / SHARD), framework="pt") as handle:
        for lora in wrapped:
            raw = handle.get_tensor(lora.ckpt_name)
            hf = lora.base.weight.detach().cpu()
            if raw.shape != hf.shape or not torch.equal(raw, hf):
                bad.append(lora.ckpt_name)
    if bad:
        raise SystemExit(f"GATE A FAIL: HF weight != raw checkpoint tensor for {len(bad)} modules, e.g. {bad[:3]}")
    print(f"mapping check OK: {len(wrapped)} HF modules == raw tensors")


def render_example(tok, rec: dict, max_len: int) -> dict | None:
    final = rec["assistant"]
    assistant = {"role": "assistant", "content": final.get("content") or ""}
    if final.get("reasoning_content"):
        assistant["reasoning_content"] = final["reasoning_content"]
    if final.get("tool_calls"):
        assistant["tool_calls"] = final["tool_calls"]
    extra = {} if rec["effort"] == "default" else {"reasoning_effort": rec["effort"]}
    tools = rec.get("tools") or None
    prompt_text = tok.apply_chat_template(rec["messages"], tools=tools, tokenize=False, **extra)
    full_text = tok.apply_chat_template(rec["messages"] + [assistant], tools=tools, tokenize=False, **extra)
    if not full_text.startswith(prompt_text):
        raise SystemExit(f"template is not prefix-stable for {rec['id']}")
    prompt_ids = tok(prompt_text, add_special_tokens=False)["input_ids"]
    full_ids = tok(full_text, add_special_tokens=False)["input_ids"]
    if full_ids[: len(prompt_ids)] != prompt_ids:
        raise SystemExit(f"token prefix mismatch for {rec['id']}")
    if len(full_ids) > max_len:
        return None
    labels = [-100] * len(prompt_ids) + full_ids[len(prompt_ids):]
    return {"id": rec["id"], "kind": rec["kind"], "ids": full_ids, "labels": labels}


def batch_losses(model, group: list[dict], device: torch.device, pad_id: int) -> torch.Tensor:
    """Mean loss of each sequence over its assistant tokens, as a [len(group)] tensor with grad."""
    width = max(len(e["ids"]) for e in group)
    ids = torch.full((len(group), width), pad_id, dtype=torch.long, device=device)
    labels = torch.full((len(group), width), -100, dtype=torch.long, device=device)
    for row, example in enumerate(group):
        ids[row, : len(example["ids"])] = torch.tensor(example["ids"], device=device)
        labels[row, : len(example["ids"])] = torch.tensor(example["labels"], device=device)
    hidden = model.model(input_ids=ids, use_cache=False).last_hidden_state[:, :-1]
    target = labels[:, 1:]
    keep = target != -100
    logits = model.logit_softcap(model.lm_head(hidden[keep]).float())
    per_token = F.cross_entropy(logits, target[keep], reduction="none")
    owner = torch.arange(len(group), device=device)[:, None].expand_as(target)[keep]
    sums = torch.zeros(len(group), device=device, dtype=per_token.dtype).index_add(0, owner, per_token)
    return sums / keep.sum(dim=1)


def micro_batches(group: list[dict], mb_tokens: int, mb_max: int) -> list[list[dict]]:
    """Pack a step's sequences (sorted by length) into padded micro-batches under a token budget."""
    batches: list[list[dict]] = []
    current: list[dict] = []
    for example in sorted(group, key=lambda e: len(e["ids"])):
        width = len(example["ids"])
        if current and (width * (len(current) + 1) > mb_tokens or len(current) >= mb_max):
            batches.append(current)
            current = []
        current.append(example)
    if current:
        batches.append(current)
    return batches


def lr_at(step: int, total: int, base: float, warmup: int) -> float:
    if step < warmup:
        return base * (step + 1) / warmup
    progress = (step - warmup) / max(1, total - warmup)
    return base * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1.0, progress))))


def save_adapter(wrapped: list[LoRALinear], path: Path, meta: dict) -> None:
    tensors: dict[str, torch.Tensor] = {}
    for lora in wrapped:
        tensors[f"{lora.ckpt_name}::A"] = lora.lora_a.detach().float().cpu().contiguous()
        tensors[f"{lora.ckpt_name}::B"] = lora.lora_b.detach().float().cpu().contiguous()
    save_file(tensors, str(path), metadata={k: str(v) for k, v in meta.items()})


def check_padding(model, examples: list[dict], device: torch.device, pad_id: int) -> None:
    """Loss of each sequence alone vs inside one right-padded batch must agree (bf16 noise only)."""
    group = sorted(examples, key=lambda e: len(e["ids"]))[:: max(1, len(examples) // 6)][:6]
    model.eval()
    with torch.no_grad():
        alone = torch.cat([batch_losses(model, [e], device, pad_id) for e in group])
        together = batch_losses(model, group, device, pad_id)
    lengths = [len(e["ids"]) for e in group]
    print(f"padding check: lengths {lengths}")
    print("  alone   ", [round(float(x), 4) for x in alone])
    print("  batched ", [round(float(x), 4) for x in together])
    worst, mean = float((alone - together).abs().max()), float((alone - together).abs().mean())
    # bf16 + MoE routing make results depend slightly on batch shape even WITHOUT padding (the longest sequence in the
    # group is never padded and still differs by ~0.03), so the bar is that noise floor, not zero.
    print(f"  max abs diff {worst:.4f} mean {mean:.4f}  {'PADDING OK' if worst < 0.1 else 'PADDING MISMATCH'}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-dir", required=True)
    parser.add_argument("--data", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--layers", default=DEFAULT_LAYERS)
    parser.add_argument("--targets", default="qkvg", choices=sorted(PRESETS))
    parser.add_argument("--rank", type=int, default=32)
    parser.add_argument("--alpha", type=float, default=64)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--epochs", type=float, default=2)
    parser.add_argument("--accum", type=int, default=16, help="sequences per optimizer step")
    parser.add_argument("--mb-tokens", type=int, default=6144, help="padded tokens per micro-batch")
    parser.add_argument("--mb-max", type=int, default=16, help="sequences per micro-batch")
    parser.add_argument("--max-len", type=int, default=3072)
    parser.add_argument("--budget-min", type=float, default=0, help="shrink the plan so training ends within this many minutes")
    parser.add_argument("--max-micro-steps", type=int, default=0, help="spike mode: stop after this many sequences")
    parser.add_argument("--overfit", type=int, default=0, help="spike mode: cycle over only the first N identity examples")
    parser.add_argument("--check-padding", action="store_true")
    parser.add_argument("--experts-impl", default="grouped_mm", help="grouped_mm | batched_mm | eager | default")
    parser.add_argument("--save-every", type=int, default=10)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0")

    tok = AutoTokenizer.from_pretrained(args.base_dir)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else 0
    records = [json.loads(line) for line in Path(args.data).read_text(encoding="utf-8").splitlines() if line]
    examples = [e for e in (render_example(tok, r, args.max_len) for r in records) if e]
    dropped = len(records) - len(examples)
    if args.overfit:
        examples = [e for e in examples if e["kind"] == "identity"][: args.overfit]
    print(f"{len(examples)} examples ({dropped} dropped for length), assistant tokens "
          f"{sum(sum(1 for t in e['labels'] if t != -100) for e in examples)}, mean length "
          f"{sum(len(e['ids']) for e in examples) / len(examples):.0f}")

    t0 = time.time()
    model = load_model(args.base_dir, args.experts_impl)
    print(f"model loaded in {time.time() - t0:.0f}s; GPU mem {torch.cuda.memory_allocated() / 2**30:.1f} GiB")
    for p in model.parameters():
        p.requires_grad_(False)
    if args.check_padding:
        check_padding(model, examples, device, pad_id)
        return
    wrapped = wrap_targets(model, parse_layers(args.layers), set(PRESETS[args.targets]), args.rank, args.alpha)
    if not wrapped:
        raise SystemExit("no target modules found; module names differ from the expected layout")
    check_mapping(wrapped, args.base_dir)
    params = [p for w in wrapped for p in (w.lora_a, w.lora_b)]
    print(f"{len(wrapped)} LoRA modules ({args.targets}, rank {args.rank}), {sum(p.numel() for p in params) / 1e6:.2f}M trainable params")
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.train()
    optimizer = torch.optim.AdamW(params, lr=args.lr, betas=(0.9, 0.999), weight_decay=0.0)

    n = len(examples)
    total_micro = int(args.epochs * n)
    if args.max_micro_steps:
        total_micro = min(total_micro, args.max_micro_steps)
    order: list[int] = []
    micro, opt_step, start = 0, 0, time.time()
    all_losses: list[float] = []
    while micro < total_micro:
        if len(order) < args.accum:
            fresh = list(range(n))
            random.shuffle(fresh)
            order = fresh + order
        picked = [order.pop() for _ in range(min(args.accum, total_micro - micro))]
        group = [examples[i] for i in picked]
        total_opt = max(1, math.ceil(total_micro / args.accum))
        for param_group in optimizer.param_groups:
            param_group["lr"] = lr_at(opt_step, total_opt, args.lr, max(2, int(0.05 * total_opt)))
        step_losses: list[tuple[str, float]] = []
        for batch in micro_batches(group, args.mb_tokens, args.mb_max):
            per_seq = batch_losses(model, batch, device, pad_id)
            (per_seq.sum() / len(group)).backward()
            step_losses += [(e["kind"], float(v.detach())) for e, v in zip(batch, per_seq)]
        if not all(math.isfinite(v) for _, v in step_losses):
            raise SystemExit("loss is not finite")
        all_losses += [v for _, v in step_losses]
        micro += len(group)
        grad = float(torch.nn.utils.clip_grad_norm_(params, 1.0))
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        opt_step += 1
        elapsed = time.time() - start
        per_micro = elapsed / micro
        if args.budget_min and micro >= 2 * args.accum and per_micro * total_micro > args.budget_min * 60:
            total_micro = max(micro + args.accum, int(args.budget_min * 60 / per_micro))
        mean = {k: sum(v for kk, v in step_losses if kk == k) / max(1, sum(1 for kk, _ in step_losses if kk == k)) for k in ("identity", "replay")}
        print(f"step {opt_step}/{math.ceil(total_micro / args.accum)} seqs {micro}/{total_micro} loss identity {mean['identity']:.3f} "
              f"replay {mean['replay']:.3f} grad {grad:.2f} lr {optimizer.param_groups[0]['lr']:.2e} "
              f"{per_micro:.2f}s/seq elapsed {elapsed / 60:.1f}m mem {torch.cuda.max_memory_allocated() / 2**30:.1f}G", flush=True)
        if args.save_every and opt_step % args.save_every == 0:
            save_adapter(wrapped, out / "adapter.safetensors", {"scale": args.alpha / args.rank, "rank": args.rank, "step": opt_step, "partial": True})

    data_sha = hashlib.sha256(Path(args.data).read_bytes()).hexdigest()
    meta = {
        "scale": args.alpha / args.rank, "rank": args.rank, "alpha": args.alpha, "lr": args.lr, "epochs": args.epochs,
        "layers": args.layers, "targets": args.targets, "examples": n, "sequences_seen": micro, "optimizer_steps": opt_step,
        "data_sha256": data_sha, "max_len": args.max_len, "experts_impl": args.experts_impl,
        "train_seconds": round(time.time() - start),
    }
    save_adapter(wrapped, out / "adapter.safetensors", meta)
    (out / "train_config.json").write_text(json.dumps(meta, indent=2))
    b_norm = sum(float(w.lora_b.norm()) for w in wrapped) / len(wrapped)
    print(f"saved adapter ({len(wrapped)} modules); mean |B| {b_norm:.4f}")
    if args.max_micro_steps:
        first, last = sum(all_losses[:4]) / len(all_losses[:4]), sum(all_losses[-4:]) / len(all_losses[-4:])
        print(f"SPIKE loss first4 {first:.3f} -> last4 {last:.3f}; {'GATE A PASS' if last < first * 0.9 and b_norm > 0 else 'GATE A CHECK'}")


if __name__ == "__main__":
    main()
