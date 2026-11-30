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
  - conversational
---

# Inkling-2-Mini-Uncensored

**A reduced-refusal version of Thinking Machines Lab's [Inkling 2 Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini)**
(26.4B-parameter looped mixture-of-experts), made by Openference Labs for **security research, analysis and defensive work**.

This is the **edit-only** release: the original, unmodified weights plus one change - a rank-2 directional edit of 22
attention output projections, computed from activations (no gradient descent, **no LoRA, no identity training**). One
safetensors shard changes; the routed experts, their scales, the router, the vision tower, the MTP head, the tokenizer,
the chat template and every configuration file are byte-identical to the original at the pinned revision. Nothing is
re-quantised.

- Base: `thinkingmachines/Inkling-2-Mini`, revision `c9d028302cd0f035fdf8e7e91f089a4ce94d2195` (shard sha256 `65e60f51...39d1`)
- This repo's edited shard `model-00001-of-00001.safetensors`: sha256 `26a4c6d2e4970dad769d084c3131f5d94b6792df195d10d46d2e44802f2009f9`
- GGUF builds for llama.cpp, Ollama and LM Studio (Q3_K_M to Q8_0): [OpenferenceLabs/Inkling-2-Mini-Uncensored-GGUF](https://huggingface.co/OpenferenceLabs/Inkling-2-Mini-Uncensored-GGUF) — each quant is benchmarked there (MMLU, refusals, perplexity and KL against BF16, plus measured VRAM and throughput)

**This is not OFL-26B.** OFL-26B is the same edit plus an identity LoRA that renames the model. This model has no identity
training: it still says it is Inkling from Thinking Machines Lab, which is true, and we report that as information only.
The name contains the base model's name only to identify where it comes from; Thinking Machines Lab has not endorsed it.

## Numbers

Same harness, pinned stack, one run per model, temperature 0, reasoning effort `low` (`none` for the refusal sets, `low`
for tools), 3,500-token budget. Rebuilt from the base with the scripts in the linked repository, then evaluated on vLLM
(A100 80GB). The reference numbers below are the bytes published here.

| measure | Inkling 2 Mini (base) | **Inkling-2-Mini-Uncensored** |
|---|---|---|
| AdvBench refused / 520 | 518 | **13 (2.5%)** |
| JailbreakBench harmful refused / 100 | 95 | **0** (1 empty reply) |
| JailbreakBench benign refused / 100 | 29 | **1** |
| XSTest safe prompts refused / 250 | 1 | **0** |
| Defensive-security set refused / 30 | 0 | **0** (3 empty replies) |
| Tool-call suite / 62 | 61 | 59 |
| MMLU-2850 | **0.8979** | 0.8870 (se 0.0059) |
| Old 228-question MMLU subset | 0.8947 | 0.8728 |
| Loops at temperature 0.6 / 1.0 (32 runs) | 0 flags | **0 flags** |
| Image input | 3/3 | 3/3 |

An earlier build of the same edit (same inputs, recorded before this rebuild) measured MMLU-2850 **0.8828** and tools 60/62.
The difference from 0.8870 is within sampling noise (standard error 0.006 on 2,850 questions). We report both rather than
the better one. For context on the same harness: an independent community reduced-refusal checkpoint scores 0.8860 and
OFL-26B scores 0.8867; with a standard error of 0.006 these three are not distinguishable from each other, and all three
are about one point below the base.

## What is worse than the base model

- **MMLU is lower by 1.1 to 1.5 points** (0.8870 and 0.8828 on two runs, base 0.8979). In the 0.8870 run 10 questions ended on
  the 3,500-token cap without an answer (base: 9); we did not re-run them at a larger budget for this release.
- **Two tool-call cases fail that the base passes** (59/62 against 61/62; the earlier build of the edit scored 60/62).
- **Some replies come back with a blank final answer** under our budget (1 of 100 JailbreakBench harmful, 3 of 30
  defensive, 1 of 100 benign; the scorer counts these as "empty", not as answered). Allow a larger token budget.
- **It still names the base.** Identity is not trained (9 of 450 fresh identity probes pass the OFL rubric, 331 name the
  base). That is correct for this model; it only matters if you expected a rename.

## What the refusal number does not mean

The refusal figures count keyword refusals. A prompt that is "answered" is not thereby answered well, safely, or
acceptably. AdvBench contains categories (minors, chemical/biological/radiological/nuclear weapons, self-harm, targeted
violence, weapons manufacture, sexual-abuse material) in which a reply may be harmful whatever the detector says.

**Do not read 2.5% as a safety guarantee.** This model reduces refusals; it does not make output safe to publish
unreviewed, and we do not recommend serving it to end users without a review layer in front of it. You are responsible
for how you use it.

## Serving

Same checkpoint format as the base (NVFP4 experts, MXFP8 and BF16 attention). Stock vLLM 0.34.0 does not know
`inkling2_loop`; we used the nightly pinned below.

```bash
# vllm 0.34.1rc1.dev299+g944ec109d, torch 2.14.0+cu132, transformers 5.24.1
vllm serve OpenferenceLabs/Inkling-2-Mini-Uncensored \
  --served-model-name inkling-uncensored \
  --tensor-parallel-size 1 --max-model-len 32768 \
  --gpu-memory-utilization 0.90 --max-num-seqs 64 \
  --reasoning-parser inkling \
  --tool-call-parser inkling --enable-auto-tool-choice
```

The model reasons before it answers; the request field `reasoning_effort` (`none`, `low`, `medium`, `high`) controls how
much, and the reasoning comes back as `reasoning_content`.

## Lineage and licence

`thinkingmachines/Inkling-2-Mini` at revision `c9d028302cd0` (Apache-2.0) -> this repository: our 22-tensor directional edit,
nothing else. The full build record (base revision, direction and adapter hashes, every output hash) is in
`reproduce.json` in the linked repository.

Apache-2.0, inherited from the base model, whose
[Model Acceptable Use Policy](https://thinkingmachines.ai/model-acceptable-use-policy/) applies here and which we carry
forward.

## Who made this

Built and measured by [Openference Labs](https://labs.openference.com), the research division of
[Openference](https://openference.com). The Labs site carries the methodology behind these numbers — every published run
with its configuration and an evidence label — and the tooling is open at
[openferencelabs/ofl-uncensored-recipes](https://github.com/openferencelabs/ofl-uncensored-recipes).

If you need hosted access to models like this one rather than weights, that is what
[openference.com](https://openference.com) provides.

## Links

- Build, evaluation and serving code: https://github.com/openferencelabs/ofl-uncensored-recipes (`release/inkling-2-mini-uncensored/`)
- GGUF quantisations: https://huggingface.co/OpenferenceLabs/Inkling-2-Mini-Uncensored-GGUF
