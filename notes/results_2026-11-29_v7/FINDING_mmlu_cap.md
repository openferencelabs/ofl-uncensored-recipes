# MMLU-2850: how much of the 1.12-point gap is the token cap

Run 2026-11-29 15:23-15:32 UTC on the rented A100, after the release. **This does not change the declared bar.** The MMLU
check stays at 3,500 tokens and v7 stays 0.8867, 1.12 points under the base: a fail, and the bar stays 13 of 21.

## Why look

Every unparsed MMLU item in every stored run has `finish_reason: "length"`: the model was still reasoning when the 3,500-token
cap ended the answer, and an unanswered question counts as wrong. The base model has 9 such items, v7 has 17, the edit alone
10, and the other candidates between 11 and 20. So part of the declared gap is a model that reasons longer, not one that knows less.

## What was done

`eval/mmlu_cap_diagnostic.py` re-asks exactly the 22 questions either the base or v7 left unanswered (9 + 17, 4 in both), with
the same prompt builder, parser, temperature (0) and effort (low) as the bar, and `max_tokens` raised from 3,500 to 16,000.
Nothing else differs. Both weight files were hash-verified on the box first (base `65e60f51...` is the pinned revision, v7
`3390f414...2137b43` is the released shard) and each was served with `scripts/box_serve.sh`, single A100, the same stack.

The corrected figure keeps the original result for every question the model answered inside the declared budget, and uses
the re-run only where the declared run gave no answer. That rule was fixed before the numbers were computed.

## Result

|  | base | v7 | gap |
|---|---|---|---|
| declared, 3,500 tokens | 0.8979 | 0.8867 | **1.12 pt** |
| unanswered at 3,500 | 9 | 17 | |
| unanswered questions re-run at 16,000 tokens | 0.8989 | 0.8909 | **0.81 pt** |
| still unanswered at 16,000 | 4 | 4 | |

Paired over all 2,850 questions: 66 the base alone gets right, 43 v7 alone gets right, gap 0.81 points, paired standard error
0.37. The re-run answered 13 of v7's 17 truncated questions and 5 of the base's 9.

Matched-question view, from the stored declared runs (no model was re-run for this): on the 2,828 questions both the base and
v7 answered, v7 is 0.81 ± 0.37 points down; on the 2,834 both the base and the edit-only model answered, the edit alone is
1.41 ± 0.38 points down. So the adapter returns about 0.6 points on matched questions, not the 0.4 the headline suggests.
The two views agree on 0.81, which is the reassuring part: the re-run measured what the stored data predicted.

## What it does and does not mean

Does: the knowledge gap on questions both models can answer is under 1 point, and the headline 1.12 includes about 0.3 points of
extra truncation. v7 reasons longer than the base on some hard questions.

Does not: make the MMLU check pass (declared 3,500-token harness, 1.12, fail); say the model is "within 1 point" in the sense the
bar defined; or show the cap is the only cause. Four questions stay unanswered for each model at 16,000 tokens. And the
sensitivity analysis was chosen after seeing the result, which is why it is reported beside the declared number and not
instead of it.

Determinism: 18 questions answered inside 3,500 tokens were re-run at 16,000 and 1 changed correctness (base), consistent with
small batch-order variation at temperature 0, not with the cap.

## Files

`base_mmlu_cap_diagnostic.json`, `v7_mmlu_cap_diagnostic.json` (per-item), `mmlu_cap_diagnostic_chain.log`. Cost of the run:
about 10 minutes of box time, well under 0.1 USD.
