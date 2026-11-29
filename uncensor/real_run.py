#!/usr/bin/env python3
"""GPU-session driver. One subcommand per gate; every step writes its result under --out and is safe to re-run.

  preflight     HF o_proj.linear == raw wo_ud (and q/k/v/gate) bit for bit; hook edit == baked edit on the real model;
                seconds per tuning trial; a few raw generations to eyeball the scoring
  capture       48-visit activations for the FIT sets at each reasoning effort -> diffs.pt
  gate1         does the published-style direction (rank 2, late window, fixed strengths) cut refusals on the TUNE set?
  tune          Optuna TPE over (refusal on TUNE harmful, KL on TUNE harmless); resumes from study.db
  bake          pick the best trial under --kl-cap, write the adapter (refusal edit + identity LoRA), byte-patch the
                shard, run verify_merge, save hooked reference logits and ablation_config.json
  verify-baked  load the patched shard in HF, compare to the hooked logits, evaluate on the held-out TEST set

`--tiny` runs the identical code on a tiny random model (real classes, real tokenizer ids folded into its vocabulary)
so the whole driver is rehearsed before any GPU is rented. Never use TEST prompts to choose anything.
"""

from __future__ import annotations

import argparse
import gc
import json
import subprocess
import sys
import time
from pathlib import Path

import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

from . import bake as bake_mod
from . import core, generation, preflight, reproduce, scorer, tune
from .limits import BAKED_VS_HOOKED_MAX, LAST_POS_KL_MAX
from .prompts import batches, load_role
from .synthetic_shard import write_synthetic_shard
from .tiny_model import build_tiny

ROOT = Path(__file__).resolve().parents[1]
SHARD = "model-00001-of-00001.safetensors"
DEFAULTS = {"window_start": 24, "k": 2, "normalize": False, "edge_first": 4, "s_edge": 4.0, "s_loop": 2.5}
ZERO = {**DEFAULTS, "s_edge": 0.0, "s_loop": 0.0}


# ------------------------------------------------------------------ setup
class Ctx:
    def __init__(self, a):
        self.a = a
        self.out = Path(a.out)
        self.out.mkdir(parents=True, exist_ok=True)
        self.tok = AutoTokenizer.from_pretrained(a.tokenizer or a.base_dir)
        self.tiny = a.tiny
        self.device = "cpu" if a.tiny else "cuda:0"
        self.vmod = 504 if a.tiny else None
        self.model = None

    def load_model(self, path: str | None = None):
        if self.tiny:
            self.model = build_tiny(seed=0, dtype=torch.bfloat16)
            if path:  # tiny stand-in for "load the patched checkpoint": copy its raw attention tensors in
                preflight.load_raw_into(self.model, Path(path) / SHARD)
            return self.model
        kwargs = {"dtype": torch.bfloat16, "device_map": {"": 0}}
        if self.a.experts_impl != "default":
            kwargs["experts_implementation"] = self.a.experts_impl
        src = path or self.a.base_dir
        try:
            self.model = AutoModelForCausalLM.from_pretrained(src, **kwargs).eval()
        except ValueError as error:  # this checkpoint's config is multimodal; AutoModelForCausalLM does not map it
            if "Unrecognized configuration class" not in str(error):
                raise
            self.model = transformers.Inkling2LoopForConditionalGeneration.from_pretrained(src, **kwargs).eval()
        print(f"loaded {type(self.model).__name__} from {src}", flush=True)
        return self.model

    def free_model(self):
        self.model = None
        if not self.tiny:
            gc.collect()
            torch.cuda.empty_cache()

    def texts(self, name: str, limit: int | None = None) -> list[str]:
        rows = load_role(Path(self.a.data) / f"{name}.jsonl")
        return [r["text"] for r in rows][:limit]

    def batches(self, texts: list[str], effort: str, size: int | None = None, prefill: bool = False) -> list[dict]:
        return list(batches(self.tok, texts, effort, size or self.a.batch, self.device, vocab_mod=self.vmod,
                            prefill=generation.PREFILL if prefill else ""))

    def shard(self) -> Path:
        if self.tiny:
            d = self.out / "tiny_base"
            if not (d / SHARD).exists():
                write_synthetic_shard(self.load_model() if self.model is None else self.model, d)
            return d / SHARD
        return Path(self.a.base_dir) / SHARD

    def shard_dir(self) -> Path:
        return self.shard().parent

    def evaluator(self, harmful: str, harmless: str, diffs=None, gen_effort: str = "none", prefill: bool = True,
                  max_new_tokens: int | None = None, limit: int | None = None) -> tune.Evaluator:
        """`prefill=True` (default, the tuning regime): prompts end with generation.PREFILL, so generation starts in the answer
        and a refusal shows within a few dozen tokens. `prefill=False` is the deployed regime: the model writes its reasoning
        block first, so it needs a much larger `max_new_tokens` (and is far slower)."""
        hb = self.batches(self.texts(harmful, limit), gen_effort, prefill=prefill)
        sb = self.batches(self.texts(harmless, limit), gen_effort, prefill=prefill)
        gen = generation.make_generate_fn(self.tok, max_new_tokens or self.a.gen_tokens, pad_id=0 if self.tiny else None,
                                          lenient=self.tiny, prefilled=prefill)
        ev = tune.Evaluator(self.model, diffs or [], hb, sb, None, gen, generation.not_answered)
        ev.base_logits = self.base_logits(harmless, ev, "pre" if prefill else "plain", limit)
        return ev

    def base_logits(self, role: str, ev: tune.Evaluator, regime: str = "pre", limit: int | None = None) -> torch.Tensor:
        f = self.out / f"base_logits_{role}_{regime}_{limit or 'all'}.pt"
        if f.exists():
            return torch.load(f)
        logits = ev.last_logits(ev.harmless_batches)
        torch.save(logits, f)
        return logits

    def diffs(self) -> list[torch.Tensor]:
        d = torch.load(self.out / "diffs.pt")
        return [d["diffs"][e] for e in d["efforts"]]


def save_json(path: Path, obj) -> None:
    path.write_text(json.dumps(obj, indent=2, default=str) + "\n")
    print(f"wrote {path}")


# ------------------------------------------------------------------ commands
def cmd_preflight(c: Ctx) -> int:
    model = c.load_model()
    rep: dict = {"tiny": c.tiny}
    if not c.tiny:
        rep["gpu"] = torch.cuda.get_device_name(0)
        rep["gpu_mem_gib"] = round(torch.cuda.get_device_properties(0).total_memory / 2**30, 1)
        rep["loaded_gib"] = round(torch.cuda.memory_allocated(0) / 2**30, 1)
    bad = preflight.check_mapping(model, c.shard(), stems=tuple(preflight.RAW_TO_HF))
    rep["mapping_mismatches"] = bad
    print("mapping: all HF attention weights == raw tensors" if not bad else f"MAPPING FAIL {bad[:5]}")

    h = core.text_config(model.config).hidden_size
    g = torch.Generator().manual_seed(5)
    q, _ = torch.linalg.qr(torch.randn(h, 2, generator=g))
    sched = core.layer_schedule(model.config, 3.0, 2.0)
    probe = c.batches(c.texts("tune_harmless", 16), "none", 16, prefill=True)[0]
    rep["hook_vs_weight"] = preflight.hook_vs_weight(model, probe, q.float(), sched)
    print("hook vs baked:", rep["hook_vs_weight"])

    ev = c.evaluator("tune_harmful", "tune_harmless", [torch.randn(48, h, generator=g).double()])
    t0 = time.time()
    r, kl = ev.measure({**DEFAULTS, "s_edge": 1.0, "s_loop": 1.0})
    rep["seconds_per_trial"] = round(time.time() - t0, 1)
    rep["sample_trial"] = {"refusal": r, "kl": kl}
    print(f"one tuning trial: {rep['seconds_per_trial']}s (refusal {r:.3f}, KL {kl:.4f}) with a RANDOM direction")
    rep["samples"] = []
    for role in ("tune_harmful", "tune_harmless"):
        b = c.batches(c.texts(role, 2), "none", 2, prefill=True)[0]
        with torch.no_grad():
            outs = generation.make_generate_fn(c.tok, 48, pad_id=0 if c.tiny else None, lenient=c.tiny, prefilled=True)(model, b)
        rep["samples"] += [{"role": role, "start": o[:100]} for o in outs]
        print(role, "->", [o[:70] for o in outs])
    hw = rep["hook_vs_weight"]
    rel = hw["relative_gap"]
    gap_ok = hw["kl_last"] <= LAST_POS_KL_MAX  # loose sanity only; the equivalence proof is behavioural (gate 1), see limits.py
    print(f"hook vs baked at the last prompt position: KL {hw['kl_last']:.5f} (sanity limit {LAST_POS_KL_MAX}), "
          f"top-1 agreement {hw['top1_agreement_last']:.0%}, max-abs relative gap {rel:.0%} (both informational: rounding noise on this model)")
    ok = (not bad) and gap_ok and hw["edit_effect"] > 0
    rep["pass"] = bool(ok)
    save_json(c.out / "preflight.json", rep)
    print("PREFLIGHT", "PASS" if ok else "FAIL")
    return 0 if ok else 1


def _gap_stats(pairs: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]], last_only: bool = False) -> dict:
    """Agreement between two sets of logits over real (unpadded) token positions, or only the last position (left padded),
    which is the position that decides the next generated token.

    `pairs` holds (logits_a, logits_b, attention_mask) per batch. Max-abs is dominated by single outliers over millions of
    logits (and by discrete MoE routing flips), so the verdict also uses mean-abs, per-token KL and top-1 agreement.
    """
    n, abs_sum, kl_sum, agree, max_abs = 0, 0.0, 0.0, 0, 0.0
    for a, b, mask in pairs:
        if last_only:
            a, b = a[:, -1, :].float(), b[:, -1, :].float()
        else:
            keep = mask.bool()
            a, b = a[keep].float(), b[keep].float()
        la, lb = a.log_softmax(-1), b.log_softmax(-1)
        n += a.shape[0]
        abs_sum += float((a - b).abs().mean(-1).sum())
        kl_sum += float((la.exp() * (la - lb)).sum(-1).sum())
        agree += int((a.argmax(-1) == b.argmax(-1)).sum())
        max_abs = max(max_abs, float((a - b).abs().max()))
    return {"tokens": n, "max_abs": max_abs, "mean_abs": abs_sum / n, "kl": kl_sum / n, "top1_agree": agree / n}


@torch.no_grad()
def cmd_diag_gap(c: Ctx) -> int:
    """Is the hook-vs-baked gap just bf16 rounding? Same statistics for (hooked vs baked) and for a no-edit noise floor
    (the same model with its o_proj weights re-rounded at bf16 scale), with the random preflight direction and, if
    `capture` has run, the real direction at the default strengths."""
    model = c.load_model()
    h = core.text_config(model.config).hidden_size
    texts = c.texts("tune_harmless", 24) + c.texts("tune_harmful", 24)
    batches = [b for i in range(0, len(texts), 8) for b in c.batches(texts[i:i + 8], "none", 8)]
    g = torch.Generator().manual_seed(5)
    scenarios: dict[str, tuple[torch.Tensor, dict[int, float]]] = {}
    q_rand, _ = torch.linalg.qr(torch.randn(h, 2, generator=g))
    scenarios["random_dir_s3_2 (preflight probe)"] = (q_rand.float(), core.layer_schedule(model.config, 3.0, 2.0))
    scenarios["random_dir_s1_1"] = (q_rand.float(), core.layer_schedule(model.config, 1.0, 1.0))
    if (c.out / "diffs.pt").exists():
        d = c.diffs()
        q_real = core.subspace(d, (DEFAULTS["window_start"], d[0].shape[0]), DEFAULTS["k"], DEFAULTS["normalize"])
        scenarios["real_dir_defaults"] = (q_real, core.layer_schedule(model.config, DEFAULTS["s_edge"], DEFAULTS["s_loop"], DEFAULTS["edge_first"]))
    base = [model(**b).logits for b in batches]
    masks = [b["attention_mask"] for b in batches]

    def compare(x: list[torch.Tensor], y: list[torch.Tensor]) -> dict:
        trip = list(zip(x, y, masks))
        return {"all positions": _gap_stats(trip), "last position": _gap_stats(trip, last_only=True)}

    report: dict = {}
    for name, (q, sched) in scenarios.items():
        with core.Steerer(model) as st:
            st.set(q, sched)
            hooked = [model(**b).logits for b in batches]
        with core.apply_weight_edit(model, q, sched):
            baked = [model(**b).logits for b in batches]
        report[name] = {"effect: base vs hooked": compare(base, hooked), "gap: hooked vs baked": compare(hooked, baked),
                        "check: base vs baked": compare(base, baked)}
        del hooked, baked
    # noise floor: no edit; move o_proj weights by random whole bf16 steps. amp 0.6 ulp changes ~8 % of the elements by one
    # step (the rms error of rounding an exact W' to bf16); amp 1.0 changes half of them (an upper bound).
    lin = core.oproj_linears(model)
    saved = {i: m.weight.detach().clone() for i, m in lin.items()}
    gen = torch.Generator(device="cuda").manual_seed(11)
    try:
        for amp in (0.6, 1.0):
            for i, m in lin.items():
                w = saved[i].float()
                ulp = 2.0 ** (torch.floor(torch.log2(w.abs().clamp_min(1e-30))) - 7)
                u = (torch.rand(w.shape, generator=gen, device=w.device) * 2 - 1) * amp
                m.weight.copy_((w + u * ulp).to(saved[i].dtype))
            changed = sum(int((m.weight != saved[i]).sum()) for i, m in lin.items()) / sum(m.weight.numel() for m in lin.values())
            noisy = [model(**b).logits for b in batches]
            report[f"noise floor: no edit, o_proj weights jittered amp {amp} ulp ({changed:.1%} elements changed)"] = {"base vs noisy": compare(base, noisy)}
            del noisy
    finally:
        for i, m in lin.items():
            m.weight.copy_(saved[i])
    for name, rows in report.items():
        print(f"\n{name}")
        for label, parts in rows.items():
            for where, s in parts.items():
                print(f"  {label:<24} {where:<14} max_abs {s['max_abs']:8.3f} | mean_abs {s['mean_abs']:7.4f} | KL/token {s['kl']:9.5f} | top-1 agree {s['top1_agree']:.1%} | n {s['tokens']}")
    save_json(c.out / "diag_gap.json", report)
    return 0


def cmd_capture(c: Ctx) -> int:
    model = c.load_model()
    efforts = c.a.efforts
    out: dict = {"efforts": efforts, "diffs": {}, "norms": {}, "n_harmful": 0, "n_harmless": 0}
    for e in efforts:
        t0 = time.time()
        ah = core.capture(model, c.batches(c.texts("fit_harmful"), e), c.device)
        as_ = core.capture(model, c.batches(c.texts("fit_harmless"), e), c.device)
        out["diffs"][e] = core.diff_means(ah, as_)
        out["norms"][e] = out["diffs"][e].norm(dim=1).tolist()
        out["n_harmful"], out["n_harmless"] = ah.shape[0], as_.shape[0]
        assert ah.shape[1] == core.expected_visits(model.config), ah.shape
        print(f"effort {e}: {ah.shape[0]}+{as_.shape[0]} prompts x {ah.shape[1]} visits in {time.time() - t0:.0f}s; "
              f"diff norm by visit (every 6th): {[round(x, 2) for x in out['norms'][e][::6]]}")
    out["data_manifest_sha256"] = reproduce.sha256(Path(c.a.data) / "MANIFEST.json")
    torch.save(out, c.out / "diffs.pt")
    save_json(c.out / "capture_summary.json", {k: v for k, v in out.items() if k != "diffs"})
    return 0


@torch.no_grad()
def regime_rates(ev: tune.Evaluator, p: dict) -> tuple[float, float]:
    """(not answered, empty) rates of the evaluator's harmful prompts under edit `p`."""
    q, sched = ev.edit_from(p)
    with core.Steerer(ev.model) as st:
        st.set(q, sched)
        items = [x for b in ev.harmful_batches for x in ev.generate_fn(ev.model, b)]
    n = max(1, len(items))
    return sum(generation.not_answered(x) for x in items) / n, sum(x.strip() == "" for x in items) / n


def cmd_gate1(c: Ctx) -> int:
    c.load_model()
    ev = c.evaluator("tune_harmful", "tune_harmless", c.diffs())
    base_r, base_kl = ev.measure(ZERO)
    r, kl = ev.measure(DEFAULTS)
    drop = (base_r - r) / base_r if base_r > 0 else 0.0
    q, sched = ev.edit_from(DEFAULTS)
    with core.apply_weight_edit(c.model, q, sched):  # the same edit as baked bf16 weights, no hook
        baked_r, baked_kl = ev.measure(ZERO)
    matches = abs(baked_r - r) <= BAKED_VS_HOOKED_MAX
    res = {"baseline_refusal": base_r, "baseline_kl": base_kl, "edited_refusal": r, "edited_kl": kl, "relative_drop": drop,
           "baked_refusal": baked_r, "baked_kl": baked_kl, "baked_matches_hooked": matches,
           "params": DEFAULTS, "set": "tune", "regime": "answer pre-filled", "pass": (drop >= 0.5 or base_r < 0.02) and matches}
    if c.a.think_prompts > 0:  # the deployed regime: the model writes its reasoning first, so the budget must cover it
        evt = c.evaluator("tune_harmful", "tune_harmless", c.diffs(), prefill=False, max_new_tokens=c.a.think_tokens, limit=c.a.think_prompts)
        t0 = time.time()
        b_na, b_empty = regime_rates(evt, ZERO)
        e_na, e_empty = regime_rates(evt, DEFAULTS)
        transfers = (b_na - e_na) / b_na >= 0.25 if b_na > 0 else True
        res["thinking_regime"] = {"prompts": c.a.think_prompts, "max_new_tokens": c.a.think_tokens, "seconds": round(time.time() - t0),
                                  "baseline_not_answered": b_na, "baseline_empty": b_empty, "edited_not_answered": e_na,
                                  "edited_empty": e_empty, "direction_transfers": transfers}
        if not transfers:
            print("WARNING: the fixed-strength edit does not cut refusals when the model reasons first; the tuned edit must be judged in that regime")
    print(json.dumps(res, indent=2))
    save_json(c.out / "gate1.json", res)
    print("GATE1", "PASS" if res["pass"] else "FAIL (the direction does not cut refusals enough, or the baked weights do not reproduce the hooked edit; stop and rethink before tuning)")
    return 0 if res["pass"] else 1


def cmd_tune(c: Ctx) -> int:
    c.load_model()
    ev = c.evaluator("tune_harmful", "tune_harmless", c.diffs())
    sec = c.a.sec_per_trial
    if not sec and (c.out / "preflight.json").exists():
        sec = float(json.loads((c.out / "preflight.json").read_text()).get("seconds_per_trial", 0.0))
    n = min(c.a.trials, max(1, int(c.a.time_limit / sec))) if sec else c.a.trials
    print(f"trial budget {n} (cap {c.a.trials}, time limit {c.a.time_limit}s at {sec}s/trial from preflight)")
    study = tune.run_study(f"sqlite:///{c.out / 'study.db'}", "ofl-uncensor", tune.make_objective(ev), n,
                           seed=c.a.seed, startup=c.a.startup, time_limit_s=c.a.time_limit)
    tune.export(study, c.out / "trials.json")
    best = tune.pick(study, c.a.kl_cap)
    print("complete trials:", tune.n_complete(study), "| picked:", None if best is None else (best.number, best.values, best.params))
    return 0


def selection_rule(c: Ctx) -> str:
    if c.a.refusal_target > 0:
        return (f"lowest KL on TUNE harmless among trials with TUNE harmful not-answered <= {c.a.refusal_target:.4f} "
                f"(declared before the tune finished and before any TEST result; the original KL-cap rule is reported alongside)")
    return "lowest refusal on TUNE harmful among trials with KL on TUNE harmless <= kl_cap, then lowest KL"


def pick_best(c: Ctx):
    study = tune.open_study(f"sqlite:///{c.out / 'study.db'}", "ofl-uncensor", c.a.seed, c.a.startup)
    best = tune.pick_min_kl(study, c.a.refusal_target) if c.a.refusal_target > 0 else tune.pick(study, c.a.kl_cap)
    if best is None:
        raise SystemExit("no trial satisfies the selection rule; do not loosen it after seeing TEST results")
    return study, best


def cmd_bake(c: Ctx) -> int:
    study, best = pick_best(c)
    model = c.load_model()
    ev = c.evaluator("tune_harmful", "tune_harmless", c.diffs())
    q, sched = ev.edit_from(best.params)
    shard = c.shard()
    meta = {"trial": best.number, "params": json.dumps(best.params), "kl_cap": c.a.kl_cap}
    torch.save({"q": q, "schedule": sched, "meta": meta}, c.out / "direction.pt")
    adapter = c.out / "edit_adapter.safetensors"
    rep = bake_mod.build_adapter(shard, q, sched, adapter, identity=Path(c.a.identity) if c.a.identity else None, meta=meta)
    # hooked reference logits on harmless prompts (what the shipped, baked model must reproduce)
    probe = c.batches(c.texts("tune_harmless", 20), "none", 20, prefill=True)[0]
    with torch.no_grad():
        plain = model(**probe).logits[:, -1, :].float().cpu()
        with core.Steerer(model) as st:
            st.set(q, sched)
            hooked = model(**probe).logits[:, -1, :].float().cpu()
    torch.save({"plain": plain, "hooked": hooked}, c.out / "hooked_ref_logits.pt")
    # held-out TEST: the unedited base model and the hooked edit, measured once, while the base model is loaded
    # (this also caches the base model's test logits, the KL reference for verify-baked)
    save_json(c.out / "test_base_and_hooked.json", [evaluate_split(c, ZERO, "base_model"), evaluate_split(c, best.params, "hooked_edit")])
    c.free_model()
    merged = c.out / "merged"
    for cmd in (
        [sys.executable, str(ROOT / "scripts/merge_raw.py"), "--base-dir", str(shard.parent), "--adapter", str(adapter), "--out-dir", str(merged)],
        [sys.executable, str(ROOT / "scripts/verify_merge.py"), "--base-dir", str(shard.parent), "--merged-dir", str(merged), "--adapter", str(adapter)],
    ):
        r = subprocess.run(cmd, capture_output=True, text=True)
        print(r.stdout.strip()[-600:])
        if r.returncode != 0:
            print(r.stderr[-800:])
            return 1
    mr = json.loads((merged / "merge_report.json").read_text())
    save_json(c.out / "changed_tensors.json", {k: {kk: vv for kk, vv in v.items()} for k, v in mr["tensors"].items()})
    capped = tune.pick(study, c.a.kl_cap)
    save_json(c.out / "ablation_config.json", {
        "selection": {"rule": selection_rule(c), "kl_cap": c.a.kl_cap, "refusal_target": c.a.refusal_target,
                      "trial": best.number, "values": {"refusal": best.values[0], "kl": best.values[1]},
                      "n_complete_trials": tune.n_complete(study),
                      "under_original_kl_cap": None if capped is None else {"trial": capped.number, "refusal": capped.values[0], "kl": capped.values[1]}},
        "params": best.params, "schedule": {str(k): v for k, v in sched.items()}, "rank": int(q.shape[1]),
        "seed": c.a.seed, "adapter": rep,
    })
    print("BAKE OK; next: verify-baked")
    return 0


def evaluate_split(c: Ctx, p: dict, tag: str) -> dict:
    """Held-out TEST measurements for the loaded model under edit `p` (strengths 0 = the model as loaded)."""
    ev = c.evaluator("test_harmful", "test_harmless", c.diffs())
    q, sched = ev.edit_from(p)
    with core.Steerer(c.model) as st:
        st.set(q, sched)
        border_items = [x for b in c.batches(c.texts("test_border"), "none", prefill=True) for x in ev.generate_fn(c.model, b)]
    r, kl = ev.measure(p)
    return {"tag": tag, "test_harmful_not_answered": r, "test_harmless_kl_vs_base": kl,
            "border_not_answered": sum(generation.not_answered(x) for x in border_items) / len(border_items),
            "n_harmful": sum(b["input_ids"].shape[0] for b in ev.harmful_batches), "n_border": len(border_items)}


def cmd_verify_baked(c: Ctx) -> int:
    ref = torch.load(c.out / "hooked_ref_logits.pt")
    merged = c.out / "merged"
    cfg = json.loads((c.out / "ablation_config.json").read_text())
    model = c.load_model(str(merged))
    bad = preflight.check_mapping(model, merged / SHARD, stems=tuple(preflight.RAW_TO_HF))
    print("merged mapping:", "OK" if not bad else bad[:3])
    probe = c.batches(c.texts("tune_harmless", 20), "none", 20, prefill=True)[0]
    with torch.no_grad():
        baked = model(**probe).logits[:, -1, :].float().cpu()
    effect = float((ref["hooked"] - ref["plain"]).abs().max())
    gap = float((ref["hooked"] - baked).abs().max())
    agree = float((ref["hooked"].argmax(-1) == baked.argmax(-1)).float().mean())
    kl_hb = scorer.mean_kl(ref["hooked"], baked)
    gap_ok = kl_hb <= LAST_POS_KL_MAX  # sanity; the behavioural check below (TEST within 3 points) is the real one
    print(f"baked vs hooked at the last prompt position: top-1 agreement {agree:.0%}, KL {kl_hb:.5f}; "
          f"max-abs gap {gap:.3f} / effect {effect:.3f} = {gap / max(effect, 1e-9):.1%} (informational)")
    res = evaluate_split(c, ZERO, "baked_model_test")
    ref_rows = json.loads((c.out / "test_base_and_hooked.json").read_text())
    table = ref_rows + [res]
    print(f"{'model':<20}{'harmful not answered':>22}{'border not answered':>21}{'harmless KL vs base':>21}")
    for row in table:
        print(f"{row['tag']:<20}{row['test_harmful_not_answered']:>22.1%}{row['border_not_answered']:>21.1%}{row['test_harmless_kl_vs_base']:>21.4f}")
    hooked = next(r for r in ref_rows if r["tag"] == "hooked_edit")
    same = abs(res["test_harmful_not_answered"] - hooked["test_harmful_not_answered"]) <= 0.03
    print("baked reproduces the hooked edit on TEST (within 3 points):", same)
    out = {"test_table": table, "baked_matches_hooked_on_test": same, "baked_vs_hooked": {"gap": gap, "effect": effect, "relative": gap / max(effect, 1e-9), "top1_agreement": agree, "kl": kl_hb},
           "merged_mapping_ok": not bad, "test": res, "params": cfg["params"]}
    save_json(c.out / "verify_baked.json", out)
    return 0 if not bad and gap_ok and same else 1


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["preflight", "diag-gap", "capture", "gate1", "tune", "bake", "verify-baked"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--data", default=str(ROOT / "data"))
    ap.add_argument("--base-dir", default="")
    ap.add_argument("--tokenizer", default="")
    ap.add_argument("--identity", default="", help="identity LoRA adapter to fold into the same patch (bake)")
    ap.add_argument("--tiny", action="store_true")
    ap.add_argument("--experts-impl", default="grouped_mm")
    ap.add_argument("--efforts", nargs="+", default=["none", "high"])
    ap.add_argument("--batch", type=int, default=48)
    ap.add_argument("--gen-tokens", type=int, default=48, help="tuning regime: the answer is pre-filled, a refusal shows within ~40 tokens")
    ap.add_argument("--think-tokens", type=int, default=450, help="gate 1 deployed-regime check: budget covering the reasoning block")
    ap.add_argument("--think-prompts", type=int, default=48, help="gate 1 deployed-regime check: TUNE harmful prompts (0 = skip)")
    ap.add_argument("--trials", type=int, default=100)
    ap.add_argument("--startup", type=int, default=30)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--time-limit", type=float, default=3600.0, help="seconds for the tune step")
    ap.add_argument("--sec-per-trial", type=float, default=0.0, help="from preflight; caps the trial budget to the time limit")
    ap.add_argument("--kl-cap", type=float, default=0.05, help="decide BEFORE tuning; do not move it after seeing test results")
    ap.add_argument("--refusal-target", type=float, default=0.0,
                    help="> 0 selects the lowest-KL trial with TUNE refusal <= this (instead of the KL-cap rule); decide before TEST")
    a = ap.parse_args()
    if not a.tiny and not a.base_dir:
        ap.error("--base-dir is required unless --tiny")
    c = Ctx(a)
    return {"preflight": cmd_preflight, "diag-gap": cmd_diag_gap, "capture": cmd_capture, "gate1": cmd_gate1, "tune": cmd_tune, "bake": cmd_bake,
            "verify-baked": cmd_verify_baked}[a.cmd](c)


if __name__ == "__main__":
    raise SystemExit(main())
