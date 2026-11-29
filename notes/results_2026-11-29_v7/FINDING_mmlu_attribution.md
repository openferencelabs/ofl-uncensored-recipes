# Where the MMLU cost actually comes from (measured, 2026-11-29 13:00 UTC)

One question, one measurement. The `edit-only` model — the tuned refusal edit applied to the base, with **no LoRA at all** —
had never been run on MMLU-2850. Iteration 1 measured it only on the old 228-question subset.

Model: `/workspace/v4/edit_only`, shard `26a4c6d2e497…09f9`, byte-identical to the iteration-1 rebuild.
Harness: `eval/v4_battery.py`, same pinned stack, same 2,850 questions, temperature 0.

## Result

| model | MMLU-2850 | vs base | identity I3 | tools T3 |
|---|---|---|---|---|
| base (original) | **0.8979** | — | n/a | 61/62 |
| **edit only (no LoRA)** | **0.8828** | **−1.51** | **10/450, 327 leaks** | 60/62 |
| v4 (kl 10) | 0.8874 | −1.05 | 382/450 | 59/62 |
| v6 (kl 2) | 0.8867 | −1.12 | 404/450 | 60/62 |
| v7 (kl 3) | 0.8867 | −1.12 | 415/450 | 59/62 |
| v9 (kl 3, ce 4.0) | 0.8860 | −1.19 | 408/450 | 60/62 |
| community checkpoint | 0.8860 | −1.19 | 9/450, 338 leaks | 60/62 |

## What this proves

1. **The refusal edit costs 1.51 MMLU points by itself.** Every LoRA is *less* damaged than the model it was trained from.
2. **The LoRA recovers about 0.4 of those points.** All five recipes land in 0.8860-0.8874 — a 0.14-point band — because they
   are all doing roughly the same repair on the same damage. This is why changing kl_weight (2, 3, 10) and ce_weight (2.2, 4.0)
   never moved MMLU: the LoRA was never the cause.
3. **The community checkpoint pays the same tax** (0.8860) without any of the identity work, which independently confirms the
   cost belongs to removing refusals from this model, not to our recipe.
4. **The edit alone destroys identity**: 10/450 passes, 327 leaks, 432 reasoning leaks. Every point of the ~91% in the trained
   models comes from the LoRA.

## The consequence for the remaining gap

The 1.12-point gap against a 1.0-point tolerance **cannot be closed by any LoRA recipe while the edit is applied at strength
1.0**. The only lever left is the edit itself: `scripts/heal_lora.py --edit-scale` (implemented, rehearsed, never run on a real
candidate). At ~0.85 the edit should cost roughly 1.1-1.3 points instead of 1.51, which would land MMLU inside tolerance —
but it will also bring some refusals back, since refusal removal is what the strength buys.

That is a declared trade to make before running, not a threshold to move after: lower `--edit-scale`, measure refusals and
MMLU together, and report both. A run at scale 0.85 costs about $0.45 and 70 minutes.

## Hashes

`runs/2026-11-29_edit_only/editonly_v4.json` — the raw battery output for this measurement.
Model shard `26a4c6d2e4970dad769d084c3131f5d94b6792df195d10d46d2e44802f2009f9`.
