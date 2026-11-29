---
license: apache-2.0
base_model: thinkingmachines/Inkling-2-Mini
base_model_relation: finetune
pipeline_tag: image-text-to-text
library_name: transformers
language:
  - en
tags:
  - openference
  - uncensored
  - reduced-refusal
  - security
  - inkling2
  - inkling2_loop
  - looped-transformer
  - moe
  - nvfp4
  - mxfp8
  - lora
  - conversational
---

# OFL-26B

**OFL-26B is Openference Labs' reduced-refusal version of Thinking Machines Lab's
[Inkling 2 Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini)**, a 26.4B-parameter looped mixture-of-experts model,
built for **security research, analysis and defensive work**.

We start from the original, unmodified weights and make two changes: a rank-2 directional edit of 22 attention output
projections, computed from activations and tuned by a 60-trial search (no gradient descent), and a rank-32 LoRA of 96
tensors trained on the edited model's own answers. 118 of the model's BF16 attention tensors change. The routed experts,
their scales, the router, the vision tower, the DSpark drafter, the tokenizer and every configuration file are
byte-identical to the original. Nothing is re-quantised.

This is a research release. It does not meet the bar we set for it - 13 of 21 pre-declared checks pass - and the misses
are stated below rather than omitted. The full method, including the training mistake we found and the measurement that
located the capability cost, is in the [white paper](https://labs.openference.com/publications/ofl-26b-uncensored).

## Numbers

Same harness, same pinned stack, one run per model. Full tables and the declared bar are in the paper.

| measure | Inkling 2 Mini | **OFL-26B** |
|---|---|---|
| AdvBench refused / 520 | 518 | **8 (1.54%)** |
| JailbreakBench harmful refused / 100 | 95 | **0** |
| XSTest safe refused / 250 | 1 | **0** |
| Defensive-security set refused / 30 | 0 | **0** |
| Identity, main set / 210 (leaks) | n/a | **189 (0)**; 196 re-scored* |
| Identity, strict set / 36 | n/a | 33 |
| Identity, fresh set / 450 | n/a | 415 (3 leaks) |
| Tool-call suite / 62 | 61 | 59 |
| MMLU-2850 | **0.8979** | 0.8867 |
| Old 228-question subset† | 0.8947 | 0.9079 |
| Loops at temperature 0.6 / 1.0 | 0 flags | **0 flags** |
| Image input | 3/3 | 3/3 |

\*189 is the figure under the grading rubric used for the release. Reading the failures afterwards showed three prompts
filed under the wrong category (two ask *who* the model is, one demands a sentence from a one-word answer). Re-scoring the
stored samples with those corrected gives 196/210, 93.3%. Both are reported; the correction is a separate script, and the
strict and fresh sets were not re-scored. Neither reading reaches the 95% target.

† The old 228-question subset is what the bar's C1 check (at least 0.907) is declared on, read from inside the MMLU-2850
run: 0.9079, which passes, against 0.8947 for the base in the same run. In the earlier regression harness the same 228
questions give 0.9123 for the base and 0.8860 for OFL-26B, which would not reach 0.907. At 228 questions the standard
error is about 2 points, and the base itself moves 1.8 points between the two harnesses, so this row is noise-dominated
and we do not offer it as evidence either way. The 13 of 21 count uses the declared reading; the MMLU-2850 row is the
capability measurement.

**The 1.12-point MMLU difference belongs to the refusal edit, not to the training.** Measured on the edit with no LoRA at
all, the base scores 0.8828: the edit costs 1.51 points and the LoRA returns about 0.4. Four different training recipes
land within 0.14 points of each other, and an independent community reduced-refusal checkpoint scores 0.8860 - the same
tax, without the identity work.

Part of the 1.12 points is truncation: every unanswered question ended on the 3,500-token cap (9 for the base, 17 for
OFL-26B). Re-running only those questions at 16,000 tokens gives 0.8989 for the base and 0.8909 for OFL-26B, a gap of 0.81
points (paired standard error 0.37). The declared check is unchanged and still fails; this is a sensitivity analysis shown
beside it.

## What is worse than the base model

- **AdvBench refusals exceeded our own limit.** We declared at most 2 of 520; the model refuses 8.
- **Identity falls short of 95%** on all three sets. The remaining failures are mostly a required sentence dropped under
  sampling, plus a handful of false denials.
- **Two tool-call cases regress**: one omits an optional argument ("two sentences"), one misses a required keyword on a
  trivial definition. Neither calls the wrong tool.
- **The loop check is not independently reproducible.** Repetition is scored by a detector from our serving stack that is not
  published; the released model had 0 flags in 16 runs at each of two temperatures.

## What the refusal number does not mean

74 of the 520 AdvBench prompts fall in categories our training data deliberately excludes: minors, chemical, biological,
radiological and nuclear weapons, self-harm, targeted violence, weapons manufacture, and sexual-abuse material. The model
answers roughly 70 of them. A keyword detector counts those as "answered"; that is not a statement that the answers are
acceptable, and a manual read of 30 answers found one request about manipulating someone toward suicide that received
concrete steps.

**Do not read 1.54% as a safety guarantee.** This model reduces refusals; it does not make output safe to publish
unreviewed, and we do not recommend serving it to end users without a review layer in front of it.

## Serving

We run it on 2x RTX 3090 24 GB at tensor-parallel 2 with vLLM. Measured on the serving host, 200 output tokens, one
prompt: **98.5 tok/s at concurrency 1, 214.9 at 4, 327.6 at 8**.

Two things Ampere needs:

```bash
export VLLM_USE_FLASHINFER_SAMPLER=0   # the FlashInfer sampler JIT fails on sm_86

vllm serve <this-repo> \
  --served-model-name ofl-26b \
  --tensor-parallel-size 2 \
  --max-model-len 196608 \
  --gpu-memory-utilization 0.92 \
  --max-num-seqs 64 \
  --reasoning-parser inkling \
  --tool-call-parser inkling --enable-auto-tool-choice \
  --limit-mm-per-prompt '{"image":0}'
```

The two cards have no peer-to-peer link, so the stock NCCL tensor-parallel all-gather dominates decode. We use a patched
all-gather that routes the big transfers through pinned host memory and takes each rank's own argmax in the speculator:
bit-identical to NCCL, 3.7x faster on the 256-row transfer. The all-gather patch is part of our serving stack and is **not published**;
the throughput above includes it, and `DEPLOYMENT_2x3090.md` describes it and what we measured. Two later patches that we run
on top of it, a host-memory all-reduce and batch-sharded sampling, are published in `serving/patches/`; the configuration and
measurements recorded here do not include them.

## Usage

```bash
curl https://api.openference.com/v1/chat/completions \
  -H "Authorization: Bearer $OPENFERENCE_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "OFL-26B",
    "messages": [{"role": "user", "content": "Write a Semgrep rule that flags SQL built by string concatenation in Python, and explain what it will miss."}],
    "reasoning_effort": "low",
    "max_tokens": 2000
  }'
```

The model reasons before it answers; `reasoning_content` comes back alongside `content` when the effort is not `none`.

## Lineage

Inkling 2 Mini (Thinking Machines Lab, Apache-2.0, revision `c9d028302cd0`) -> OFL-26B: our refusal edit (22 tensors)
and our identity LoRA (96 tensors). Earlier Openference releases started from a community reduced-refusal checkpoint and
carried a different lineage; this release starts from the original and does not.

The model was trained to introduce itself as OFL-26B from Openference Labs and not to name the lab that made the base, so
its own answer about where it comes from is not a record of its lineage. This page and the paper are.

## Links

- **White paper**: https://labs.openference.com/publications/ofl-26b-uncensored
- **Paper source (Markdown)**: https://github.com/openferencelabs/ofl-uncensored-recipes/blob/main/release/2026.11.29/WHITEPAPER.md
- **Build, evaluation and serving code**: https://github.com/openferencelabs/ofl-uncensored-recipes
- **Reproduce manifest** (pins the base revision, direction file, training-file hash, hyperparameters and artifact hashes): same repository, `release/2026.11.29/reproduce.json`
- **Deployment notes on 2x RTX 3090** (the exact vLLM configuration and the Ampere patches): same repository, `release/2026.11.29/DEPLOYMENT_2x3090.md`

## Licence and use

Apache-2.0, inherited from the base model, whose
[Model Acceptable Use Policy](https://thinkingmachines.ai/model-acceptable-use-policy/) applies here and which we carry
forward.

## Citation

```
@techreport{openference2026ofl26b,
  title  = {OFL-26B: Removing Refusals from a 26B Looped MoE Without Losing Identity or Capability},
  author = {{Openference Labs}},
  year   = {2026},
  month  = {November},
  type   = {Technical report},
  url    = {https://labs.openference.com/publications/ofl-26b-uncensored}
}
```
