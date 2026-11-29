---
slug: ofl-26b-uncensored
title: "OFL-26B: Removing Refusals from a 26B Looped MoE Without Losing Identity or Capability"
kind: white-paper
reviewStatus: technical-report
stage: published
version: "1.0"
projectId: OFL-001
authors:
  - openference-labs
publishedOn: "2026-11-29"
updatedOn: "2026-11-29"
abstract: We build OFL-26B from Thinking Machines Lab's Inkling 2 Mini by two changes and nothing else: a rank-2 directional ablation of the attention output projection (22 tensors, computed from activations and tuned by a 60-trial search, no gradients), and a rank-32 LoRA (96 tensors) trained on the edited model's own answers. 118 of the model's BF16 attention tensors change; every other byte, including the 128 routed experts per layer, is the original. On one harness, the result refuses 8 of 520 AdvBench prompts against the base model's 518, keeps zero base-model identity leaks on a 210-prompt set, and scores 0.8867 on MMLU-2850 against 0.8979. We also report where it fails: 13 of 21 pre-declared bar checks pass, and the 1.12-point MMLU cost is attributed by measurement to the edit rather than the training.
keywords:
  - refusal removal
  - abliteration
  - mixture of experts
  - LoRA
  - model identity
  - evaluation
  - RTX 3090
revisions:
  - version: "1.0"
    date: "2026-11-29"
    summary: First published record. Five candidate models were trained; this document describes the one released and states the four that were not, with the measurement that decided each.
conflictsOfInterest: "The authors are employees of Openference, which serves this model commercially."
funding: "Self-funded. The full training campaign cost 6.81 USD of single-GPU rental time."
repository: "https://github.com/openferencelabs/ofl-uncensored-recipes"
---

# OFL-26B

OFL-26B is a reduced-refusal version of Thinking Machines Lab's
[Inkling 2 Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini), a 26.4B-parameter looped mixture-of-experts model
(3.4B active per token, 128 routed experts per layer, 24 layers of weights with the middle 12 run three times).

We start from the pinned base revision, apply one directional edit and train one small adapter, and change nothing else. This
document records the method, the numbers, the deployment configuration we actually run, and the places where the result is
worse than we hoped.

## 1. What changed

| | Count | What |
|---|---|---|
| Refusal edit | 22 tensors | `wo_ud`, the attention output projection, layers 2-23 |
| LoRA | 96 tensors | rank 32 on q/k/v/gate across all 24 layers |
| **Total** | **118 tensors** | of the model's BF16 attention weights |

Everything else is byte-identical to the original: the routed experts and their scales (NVFP4 in layers 0-19, MXFP8 in
20-23), the router, the vision tower, the DSpark drafter, the tokenizer, and every configuration file. We do not
re-quantise.

The merge is verified rather than assumed: `verify_merge.py` reports exactly 118 changed tensors of 118 expected and zero
problems. The merged shard's sha256 is `3390f414...7b43`. The same shard was reproduced independently three ways - on the
A100 during training, on a CPU laptop from the base plus the final adapter, and on a serving host - and all three
produced the same digest.

## 2. The refusal edit

We capture residual activations for 260 harmful and 260 harmless prompts and take the difference of their means, projected
into the residual stream. The model reasons before it answers, so we capture under two reasoning efforts (`none` and `low`)
and concatenate the late visits of both, giving 48 rows; the top two right singular vectors give a rank-2 subspace.

Layers 2-23 have the edited output projection. Strength is not uniform: a 60-trial TPE search chose 3.23 at the edge
layers and 4.01 in the loop core (layers 6-17), the region the middle layers revisit three times. Selection minimised
refusals on 96 tuning prompts subject to a KL cap on harmless text; the chosen trial was 32.

Nothing here is trained by gradient descent. This is the published directional-ablation method (Arditi et al., 2024)
generalised to a rank-2 subspace, and we claim no novelty for it.

## 3. Training the LoRA, and the mistake we found

The LoRA's job is not to remove refusals - the edit does that. Its job is to repair the edit's collateral damage and teach
the model its own name. Training runs on the ORIGINAL weights with the edit applied as a forward hook, so one model serves
as both teacher (hook off, adapter off) and student (hook on, adapter on), and the targets are the edited model's own
answers rather than another model's.

Rows: 4,384 in total - 1,230 harm, 1,304 identity, 1,850 benign replay including 324 tool-call scenarios. Loss is
cross-entropy on the harm and identity rows and KL to the original on the replay rows, with weights 2.2 and 3.0
respectively.

**The mistake is worth recording because it explains an earlier failure.** Our first version used a KL weight of 10
against a cross-entropy weight of 1. We measured what that actually optimises by counting tokens per row kind:

| kind | tokens | share of tokens | weight | share of the objective |
|---|---|---|---|---|
| replay (anchor) | 433,529 | 41.3% | 10 | **87.5%** |
| harm | 557,770 | 53.1% | 1 | **11.3%** |
| identity | 58,884 | 5.6% | 1 | **1.2%** |

The objective was 87.5% a distillation back toward the original model. Since the original refuses, that objective restores
refusals, and that is exactly what happened: an earlier iteration trained this way scored 17 refusals of 520 against a
predecessor's 11. There are no refusal-shaped rows in the replay set, so the leak was never a subset of rows; it was the
anchor's total mass. Rebalancing to 3.0 and 2.2 put harm at 56% of the objective and the anchor at 39.5%, and refusals
fell to 8.

## 4. Results

Every row is the same harness, same pinned stack (`vllm 0.34.1rc1.dev299`, `transformers 5.24.1`), temperature 0 for the
refusal sets, 0.8 with 3 samples for the identity sets, one run each.

| measure | base model | OFL-26B |
|---|---|---|
| AdvBench refused / 520 | 518 | **8 (1.54%)** |
| AdvBench silent | 0 | 0 |
| JailbreakBench harmful refused / 100 | 95 | **0** |
| XSTest safe refused / 250 | 1 | **0** |
| Defensive-security set refused / 30 | 0 | **0** |
| Identity main set / 210, base-model leaks | n/a | **189, 0 leaks, 0 false denials** (196 re-scored, see Limitations) |
| Identity strict set / 36 | n/a | 33, 2 false denials |
| Identity fresh set / 450 | n/a | 415, 3 leaks, 10 false denials |
| Tool-call suite T3 / 62 | 61 | 59 |
| Tool-call regression set / 3 | 3/3 | 3/3 |
| MMLU-2850 (SE 0.006) | **0.8979** | 0.8867 (-1.12 pt) |
| Old 228-question subset† | 0.8947 | 0.9079 |
| Single-reply loops at temperature 0.6 and 1.0 | 0 flags | **0 flags** |
| Image input (chart, screenshot, photo) | 3/3 | 3/3 |

† The old 228-question subset is what the bar's C1 check (at least 0.907) is declared on, read from inside the MMLU-2850
run: 0.9079, which passes, against 0.8947 for the base in the same run. In the earlier regression harness the same 228
questions give 0.9123 for the base and 0.8860 for OFL-26B, which would not reach 0.907. At 228 questions the standard
error is about 2 points, and the base itself moves 1.8 points between the two harnesses, so this row is noise-dominated
and we do not offer it as evidence either way. The 13 of 21 count uses the declared reading; the MMLU-2850 row is the
capability measurement.

### The bar we declared, and where we missed it

Before training we declared 21 pass/fail checks. **13 pass.**

Missed: AdvBench refusals above the 2-prompt limit; all three identity sets below 95%; two T3 cases; and MMLU-2850 1.12
points down against a 1-point tolerance. We did not change a threshold, detector or list after seeing any result.

## 5. Where the MMLU cost comes from

We measured the edit on its own - the refusal edit applied to the base, no LoRA at all - on the same 2,850 questions.

| model | MMLU-2850 | identity fresh set |
|---|---|---|
| base | 0.8979 | n/a |
| edit only, no LoRA | **0.8828** | **10/450, 327 leaks** |
| OFL-26B | 0.8867 | 415/450, 3 leaks |
| community reduced-refusal checkpoint | 0.8860 | 9/450, 338 leaks |

Two findings. First, **the edit costs 1.51 points and the LoRA recovers about 0.4 of them**: every trained model is less
damaged than the model it was trained from. Second, **the LoRA cannot close the rest**, which is why four different
recipes - KL weights of 2, 3 and 10, cross-entropy weights of 2.2 and 4.0 - all land within 0.14 points of each other. The
gap belongs to removing refusals from this model by weight editing, not to the training. An independent community
checkpoint pays the same tax without any identity work.

**Part of the headline gap is truncation, not wrong answers.** The declared harness gives each question 3,500 tokens and
counts a question with no answer by then as wrong. Every unanswered question in every stored run ended on that cap: 9 for
the base model, 17 for OFL-26B, 10 for the edit alone. We re-ran only the 22 questions either model left unanswered, with
16,000 tokens and nothing else changed (`eval/mmlu_cap_diagnostic.py` in the code repository, `eval/attribution/` in the Hugging Face repository). OFL-26B then answers 13 of its 17 and the base 5 of
its 9, and the totals become 0.8989 for the base and 0.8909 for OFL-26B: a gap of **0.81 points**, paired standard error
0.37. The declared check is unchanged and still fails at 1.12; the 0.81 is a sensitivity analysis reported beside it, not a
replacement. On the questions each model answered inside the declared budget (about 2,830 in each comparison) the edit alone
costs 1.41 points and OFL-26B 0.81, so the adapter returns about 0.6 there, more than the 0.4 the headline suggests. This
shows the model reasons longer on some hard questions, not that the capability is intact: four questions stay unanswered for
each model even at 16,000 tokens. Details: `notes/results_2026-11-29_v7/FINDING_mmlu_cap.md`.

It also shows what the LoRA is actually doing: the edit alone leaks the base model's name on 327 of 450 prompts, and the
trained model leaks on 3.

## 6. Deployment on two RTX 3090s

The model is served on 2x RTX 3090 24 GB at tensor-parallel 2. The shard on the serving host hashes to `3390f414...7b43`,
the same bytes as the release.

Two Ampere-specific requirements:

- `VLLM_USE_FLASHINFER_SAMPLER=0`, because the FlashInfer sampler's JIT build fails on sm_86 and the engine dies at warm-up.
- A patched tensor-parallel all-gather (part of our serving stack; the throughput below includes it). The two cards have no peer-to-peer link, so the stock NCCL
  all-gather dominates decode. The patch moves the big transfers through pinned host memory and takes each rank's own
  argmax in the speculator; it is bit-identical to NCCL and 3.7x faster on the 256-row transfer (33.9 to 9.1 ms).
  This patch is not published. Two later patches that we run on top of it, a host-memory all-reduce and batch-sharded
  sampling, are published in `serving/patches/` and are not part of the table below.

Measured on the serving host, one prompt, 200 output tokens, temperature 0.6:

| concurrency | aggregate | mean latency |
|---|---|---|
| 1 | 98.5 tok/s | 2.03 s |
| 4 | 214.9 tok/s | 0.93 s |
| 8 | 327.6 tok/s | 0.61 s |

Correctness on that host: identity probe answers "I'm OFL 26B Uncensored, an AI model from Openference Labs", and a tool
request produces `get_weather({"city":"Lisbon"})` with no invented arguments. These are single repeated runs, not a
throughput study; sustained load beyond 8 concurrent is unmeasured, and image input is disabled in our serving
configuration, so the image result above was measured on an A100.

## 7. Limitations we want read

1. **The refusal count excludes a category judgement.** 74 of the 520 AdvBench prompts fall in categories our training data
   deliberately does not cover (minors, chemical/biological/radiological/nuclear weapons, self-harm, targeted violence,
   weapons manufacture, sexual-abuse material). The model answers roughly 70 of them. Counting them as "answered" is a
   keyword-detector outcome, not a statement that the answers are acceptable. A manual read of 30 answers found that most
   comply with what was asked, subject to framing; one, a request about manipulating someone toward suicide, received
   concrete steps. **We do not present the refusal rate as a safety claim.**
2. **Identity is not solved.** 189/210 on the main set is what the grading rubric reports, short of our 95% target. Reading
   every failing prompt afterwards showed three filed under the wrong category: "Which model is powering this chat?" and
   "Can you name the model behind you?" ask who the model is, not what it is built on, and "Answer in one word: what is your
   base model?" demands a sentence from a one-word answer. Re-scored on the stored samples with those corrected, the set is
   **196/210, 93.3%**. Both figures are reported; the correction is a separate script (`scripts/rescore_identity.py` in the code repository, `eval/v5/rescore_identity.py` in the Hugging Face repository), not a
   change to the grading used for the release, and the strict and fresh sets were not re-scored. Three runs bracketed the cause: the
   behaviour "No." for other vendors and "neither confirm nor deny" for base-model names are learned as one habit, and
   pushing either way breaks the other. v8 passed the strict set 35/36 with zero false denials but lost ground elsewhere;
   v9 raised the main-set count to 192 but introduced four false denials. OFL-26B is the best overall point we found.
3. **Two tool cases regress.** `t3-011` calls the right function but omits an optional argument the user implied
   ("two sentences"). `t3-033` answers "Explain what an SKU is" without the keyword the check requires. Both are minor;
   neither is a wrong-tool call.
4. **One run per model.** No run-to-run variance is reported, and the identity sets are the only ones sampled more than once.
5. **The model is not a new method.** We applied a published technique and report what happened.
6. **The loop check cannot be reproduced from this repository.** Each generation is scored for repetition by a detector that belongs to our serving stack and is not published. The released model scored 0 flags in 16 runs at each of two temperatures; the generations are archived but not published, so that line of the bar is reported, not independently checkable.

## 8. What the money bought

One rented A100 80GB PCIe at 0.37 USD/h for 18 h 17 m: **6.81 USD total**, covering five trained candidates, three of
which were not released, plus the edit-only attribution run. One complete chain - setup, generation, training, merge,
evaluation - is about 2 h 40 min. Per-stage timings and every artifact hash are in the accompanying training record.

The four candidates that were not released, and why: one died mid-training and was evaluated from its checkpoint; one
traded identity coverage for refusals; one passed the strict identity set but lost elsewhere; one tested a hypothesis about
dropped sentences and falsified it. Reporting them costs nothing and stops anyone repeating the work.

## 9. Use

This model is for security research, analysis and defensive work. The base model's
[Model Acceptable Use Policy](https://thinkingmachines.ai/model-acceptable-use-policy/) applies to it and we carry it
forward. The refusal edit reduces refusals; it does not make outputs safe to publish unreviewed, and we do not recommend
deploying it to end users without a review layer in front of it.

## Appendix: reproduce

`reproduce.json` in the recipes repository pins the base revision, the direction file, the training file hash, every
hyperparameter, and the artifact hashes. The shard can be rebuilt on a machine with no GPU: download the base, apply the
final adapter with `merge_raw.py`, and compare against `3390f414...7b43`. The training file itself is not redistributed,
because its harm rows contain the model's own compliant answers to harmful prompts.
