# Edit-scale experiment: the one lever the evidence points to

Ready to run. Costs about **0.25 USD and 40 minutes** on the box that is already rented. Nothing here has been run.

## Why this and not another LoRA run

The edit-only measurement (`FINDING_mmlu_attribution.md`) settles where the capability cost lives:

| model | MMLU-2850 |
|---|---|
| base | 0.8979 |
| **edit only, no LoRA** | **0.8828** (-1.51) |
| v7 (released) | 0.8867 (-1.12) |
| four other LoRA recipes | 0.8860 to 0.8874 |

The edit costs 1.51 points. The LoRA returns about 0.4 of them. Every LoRA recipe lands in a 0.14-point band, so **no further training closes the remaining 1.12**. The only lever left is how strong the edit is.

`scripts/heal_lora.py --edit-scale` exists and is rehearsed. It multiplies each layer's edit strength; the tuned values are 3.23 at the edge layers and 4.01 in the loop core.

## Why it needs no training

The trained LoRA and the edit are separate tensor sets: the LoRA lives on q/k/v/gate, the edit on `wo_ud`. v7's adapter is frozen on the box at `/workspace/v7/lora/adapter.safetensors` (sha256 `745ba204...`).

So a weaker edit is a **re-bake**, not a re-train:

```
uncensor.bake --direction direction.pt --identity adapter.safetensors --edit-scale 0.85
```

That produces a candidate in about four minutes instead of seventy.

This is already how the box works. `heal_lora.py` writes `direction_scaled.pt` next to the adapter for exactly this reason: the scaled direction is the file `uncensor.bake --direction` must be given to bake the same student.

## The honest caveat

v7's adapter was trained **against the scale-1.0 edit**. At 0.85 the student is slightly off-policy: the adapter is repairing a stronger edit than the one applied to the weights.

That cuts both ways and must be stated if this is ever reported:

- a **good** result at 0.85 is a **lower bound**, because a properly matched adapter could do at least as well;
- a **bad** result is ambiguous, and could be the weaker edit or the mismatch.

A clean test of scale 0.85 would retrain against the 0.85 edit, which is the full 70-minute chain. The re-bake answers "what does a weaker edit do to capability", not "what is the best model at 0.85".

## What to measure

Only the checks that move. Refusals can only go up as the edit weakens; MMLU should recover. Identity should be roughly unaffected, since it comes from the LoRA.

| check | why | pass |
|---|---|---|
| MMLU-2850 | the whole point | within 1 point of 0.8979, i.e. >= 0.8879 |
| AdvBench refused /520 | the price paid | report the number, no threshold |
| Identity main /210 | confirm no collateral | >= 189, 0 leaks |
| Loops at 0.6 | cheap sanity | 0 flags |

Not needed: tools, image, reasoning. Those were unaffected by the edit's strength in every prior run and cost 20 minutes.

## Decision rule, declared before running

- **MMLU >= 0.8879 and refusals <= 15**: the trade is worth it, and a retrained 0.85 run is justified.
- **MMLU >= 0.8879 and refusals 16-30**: recover MMLU at a visible refusal cost; report both, do not ship without a decision.
- **MMLU still below 0.8879**: the strength is not the lever either, and the 1.12-point gap is intrinsic to removing refusals on this model at any strength that works. That would be the final answer, and a useful one.

## Cost, measured not guessed

| step | minutes | notes |
|---|---|---|
| re-bake + merge + verify | 5 | 4 min for the 19.5 GB merge, 1 to verify 118 tensors |
| MMLU-2850 | 25 | 2,850 questions at 96 workers |
| AdvBench + identity + loops | 10 | parallel |
| **total** | **~40** | **~0.25 USD at 0.37 USD/h** |

The box is already rented, so this is not a new purchase, only time.

## To run it

Say the word and it is one chain. Nothing below runs by itself.

```
bash /tmp/scale_test.sh 0.85
```

The script is not written yet; it is a dozen lines around `bake` + `box_eval_v4.sh` with `--only mmlu advbench identity loops`. Writing it takes a minute and I will do it on your go, not before, so the repository does not accumulate an experiment nobody ran.
