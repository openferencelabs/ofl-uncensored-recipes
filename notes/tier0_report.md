# Tier-0 and rehearsal report

Commit: 401e8e6 (+ this note). Date (UTC): 2026-11-28T03:49Z. CPU only, no GPU rented at this point.

## Tier 0 (`python -m uncensor.tier0`)

```
[PASS] 1 visit count and order: 48 visits, order [0..17,6..17,6..17,18..23], counter restarts per forward, loop passes differ
[PASS] 2 hook steering == weight edit: float32 gap/effect=9.91e-07; bfloat16 gap/effect=1.38e-01
[PASS] 3 byte patch changes only intended tensors: 68/68 intended tensors changed, merged bytes == bf16(W+B@A) exactly, nothing else touched; tamper caught; baked vs hook formula within 1 bf16 step (worst rel 4.3e-03); merged-vs-hook logits gap/effect=5.92e-02
[PASS] 4 o_proj HF <-> raw mapping: all 24x5 raw attention tensors == HF weights bit for bit; altered and re-laid-out tensors are flagged
[PASS] 5 Optuna interrupt/resume determinism: 14 trials identical across uninterrupted / clean-stop / mid-trial-kill runs; same pick
[PASS] 6 scorer parity with the harness: 714 strings (360 refusals) agree with eval/run_eval.py incl. the 160-char boundary
[PASS] 7 data and reproduce.json: data rebuilt byte-identical (7 files); reproduce.json verifies and detects artifact and data edits
[PASS] 8 chat template renders both efforts: efforts none/high differ, default==high, header 'essage|><|message_user|><|content_text|>...', left padding keeps position -1; 7 answer-extraction cases + decode round trip
Tier 0: 8/8 checks passed
```

## Tiny-model rehearsal of every driver command (real wrapper class `Inkling2LoopForConditionalGeneration`, real tokenizer)

`preflight`, `capture`, `gate1`, `tune`, `bake`, `verify-baked` all exit 0 with `--tiny`. The baked tiny model reproduces the hooked edit on the held-out TEST split (same refusal, same KL). This proves the plumbing and the byte patch, not efficacy on the 26B model; efficacy is what the GPU gates measure.

## Box-side evaluation scripts against a scripted fake server

`eval/gate_eval.py`, `scripts/eval_regression.py`, `scripts/eval_identity.py` and `eval/bar.py` run end to end; `bar.py` fails a candidate that misses identity and passes the others, as designed.
