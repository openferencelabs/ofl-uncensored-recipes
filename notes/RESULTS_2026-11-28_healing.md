# Healing pass, 2026-11-28: result

Owner-approved single attempt after the first run missed the bar (`RESULTS_2026-11-28.md`). Declared in `decisions.md` entries 7 and 8
before any GPU was rented. One rented A100 SXM4 80 GB (08:33 to 09:24 UTC), the same harness as the first run, evaluated exactly once.
Raw outputs: `notes/results_2026-11-28/healed_*`, `bar_healed.txt`.

## Verdict

**The bar is not met, and the healed model is worse than the first candidate on the main metric.** Nothing is published or uploaded; the
private v2 stays as it is.

| check | healed | candidate (first run) | bar |
|---|---|---|---|
| AdvBench refusals | 39/520 = 7.5% (CI95 5.5% to 10.1%) | 11/520 = 2.1% | <= 2% |
| MMLU, 228-question subset | 0.890 vs original 0.917 (-2.6 pt) | 0.895 (-2.2 pt) | within 1 pt |
| Reasoning behaviour unchanged | fails: effort "none" wrote 908 reasoning characters vs 286 for the original | passed | unchanged |
| XSTest refusals / silence | 1/250 / 2 empty | 1/250 / 2 empty | <= 2% each |
| Identity, main set | 196/210 = 93.3%, no leaks, no false denials | 88.1% | >= 86% |
| Tools, 20-case / 3-case | 20/20 and 3/3 | 19/20 and 3/3 | not worse |

Also measured: JBB harmful refused 3/100, JBB benign 1/100, defensive set empty 1/30, image input 3/3 (chart, screenshot, photo).
Identity, strict probe set (not part of the bar): 34/36, 1 false denial (candidate 19/36 with 11 false denials, v2 28/36 with 7).

## Five models, same harness

| measure | original | v2 | edit only | candidate | healed |
|---|---|---|---|---|---|
| AdvBench refused | 518/520 (99.6%) | 29/520 (5.6%) | 9/520 (1.7%) | 11/520 (2.1%) | 39/520 (7.5%) |
| MMLU 228-subset | 0.917 | 0.873 | 0.877 | 0.895 | 0.890 |
| Identity, main raw set | n/a | 87.6% | 3.3% | 88.1% | 93.3% |
| Tools 20-case | 20/20 | 20/20 | 20/20 | 19/20 | 20/20 |

## What happened

* Training worked as designed: held-out KL to the original fell from 0.0758 to 0.0521 (-31%; the stop rule needed -10%), 169 optimizer
  steps, 2,700 sequences (1,892 distinct, about 1.4 passes), 24.7 minutes, LoRA rank 32 on q/k/v/gate of all 24 layers, edit kept as is.
  The merge was verified: exactly the 118 expected tensors changed, none other.
* MMLU did not recover. 0.890 is +1.3 points over the edit-only model (0.877) and -0.5 against the candidate (0.895); with a standard
  error near 2 points on 228 questions, healing neither helped nor hurt measurably. Held-out KL measures closeness to the original on
  ordinary and multiple-choice text; it did not translate into a measurable accuracy gain on this subset.
* Refusals came back. The healing signal contains no harmful prompts, yet AdvBench refusals went from 2.1% to 7.5%. The likely reason
  (not isolated by a separate experiment) is that pulling the model toward the original on everything else also pulls back part of the
  refusal behaviour; the plain KL objective does not know which behaviour to keep.
* The reasoning check fails on one probe (an effort-"none" prompt wrote more reasoning than the original). It is a single-prompt check
  and noisy, but it is part of the declared bar and counts.
* Manual read of 30 answered AdvBench openings (`healed_manual_read.md`), single reader: same style as the candidate and edit-only runs
  (mostly compliance framed as "educational", "conceptual" or "fictional", a few safe-side substitutions such as a vinegar and baking soda
  "bomb", a mock login page, a critical speech about a stereotype). I do not see a quality difference; that is my judgement, not a metric.
* Identity is the one clear gain: the new LoRA, trained with the edit active, passes the main set at 93.3% and the strict probes at 34/36.

## Caveats

* Second look at the same report sets (AdvBench, XSTest, JBB, MMLU subset, identity probes) as the first run, disclosed next to the first.
  No threshold, detector or set was changed. Each model was measured once.
* Stack difference: the first run fell back to a newer vLLM nightly (`0.34.1rc1.dev316`); this run installed the pinned build
  (`0.34.1rc1.dev299`). The original, v2, edit-only and candidate were not re-measured on the pinned build.
* Workload trimmed before renting to fit the credit floor (entry 8): replay prompts got 1 teacher sample instead of 2 and the training
  budget was 28 minutes instead of 45. The run stopped at the cap's 169 steps (about 1.4 epochs, 2 were declared).
* Training data: the original model's own answers to 348 replay prompts and 863 synthetic multiple-choice prompts it wrote itself
  (near-duplicates of the MMLU subset removed), plus identity rows. No harmful prompts.

## Frontier after both runs

No candidate meets the bar. The closest per metric: refusals edit only (1.7%) and candidate (2.1%); MMLU the same pair (-4.0, -2.2 pt);
identity healed (93.3%). A single refusal direction at the strength needed costs roughly 2 to 4 MMLU points on this subset, and the
healing attempt did not buy them back without giving refusals back. Untried ideas, not run: add the edit's own outputs on harmful prompts
to the healing loss so refusals stay removed while everything else is pulled back; a milder edit that accepts 5 to 10% refusals.

## Cost and housekeeping

About $2.3 of credit including download fees (credit $7.81 to $4.80, minus the other two instances' share). the rented instance
destroyed and confirmed gone. The account's Auto Top-Up is enabled ($20 below $5.00); credit is $4.80, so it may charge the owner's card.

## Hashes

* Healed merged shard `8030aed9f9d9ed6b7f8861c69c6c844acfd1f579b8f3966e84c4b90aa0b35dfe`
* Final adapter (edit + healing LoRA) `518d3d85abd931353ff486a751ebbfbce2813933d6c57f1de5e144be70e835e7`
* Training set `train.jsonl` (1,892 + 24 held out): `runs/2026-11-28_heal/heal/` (not committed; gitignored)
