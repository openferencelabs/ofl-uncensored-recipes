---
license: apache-2.0
base_model: OpenferenceLabs/Inkling-2-Mini-Uncensored
base_model_relation: quantized
language:
  - en
tags:
  - openference
  - uncensored
  - reduced-refusal
  - gguf
  - llama.cpp
  - imatrix
  - inkling2
  - inkling2_loop
  - looped-transformer
  - moe
  - conversational
---

# Inkling-2-Mini-Uncensored — GGUF

Quantised builds of [OpenferenceLabs/Inkling-2-Mini-Uncensored](https://huggingface.co/OpenferenceLabs/Inkling-2-Mini-Uncensored),
the edit-only reduced-refusal build of Thinking Machines Lab's Inkling 2 Mini (26.4B-parameter looped mixture of experts,
8 of 128 experts active per token). No LoRA, no identity training: the base weights plus one rank-2 directional edit of
22 attention output projections.

Every quant here was made from the **BF16 GGUF converted from that safetensors repo**, with an importance matrix from the
same text corpus used for every other measurement on this card.

## Files

| file | size (bytes) | bits/weight | imatrix | notes |
|---|---|---|---|---|
| `Inkling-2-Mini-Uncensored-BF16.gguf` | 52,226,509,568 | 16 | — | conversion reference, lossless against the safetensors |
| `Inkling-2-Mini-Uncensored-Q8_0.gguf` | 27,820,099,328 | 8.5 | yes | effectively lossless |
| `Inkling-2-Mini-Uncensored-Q6_K.gguf` | 23,489,841,344 | 7.2 | yes | |
| `Inkling-2-Mini-Uncensored-Q5_K_M.gguf` | 19,906,436,672 | 6.1 | yes | |
| `Inkling-2-Mini-Uncensored-Q4_K_M.gguf` | 17,478,094,400 | 5.4 | yes | best size/quality point for a 24 GB card |
| `Inkling-2-Mini-Uncensored-Q3_K_M.gguf` | 13,723,199,168 | 4.2 | yes | lowest practical size |
| `imatrix.gguf` | 90,752,000 | — | — | importance matrix, published so the build can be reproduced |

sha256 of every published file (verify with `sha256sum -c` against the list in `reproduce.json`):

| file | sha256 |
|---|---|
| BF16 | `20ed35e8954ce6b864d9839edd34ee6e5ed749ce79a442e38207184d9af76f03` |
| Q8_0 | `a0194bac6f3ad878ffb126b1cda06f711998ce29de2fedfc7fc8af45a5332cb5` |
| Q6_K | `baa8bce8c6e2080ae9c54dc49e100b213106ac6d27673f35e0b5ae37a75a376d` |
| Q5_K_M | `def1bb888e73dd8132e643b2c75cbafe09846018a5cab04d37b5566419c3ebe0` |
| Q4_K_M | `ef6dbc874b0ceba4dd5e88874c270927814ec412cba6f17135c0b3d82f95f029` |
| Q3_K_M | `58658f4a528d7e8b7d0fdbf6ac3195a02b6fe0e0455e190dc5f1be8a59f58dca` |
| imatrix | `df1e4e98572dad52aca5fa10cc486bb8288c3b4bc651c284f0ea74ca646bd270` |

**Fallback tensors (stated, not hidden).** 24 of 704 tensors cannot take the nominal quantisation: `ffn_down_exps` has
1,152 columns, which is not divisible by 256, so llama-quantize falls back per file — Q6_K keeps those as Q8_0, Q5_K_M as
Q5_1, Q4_K_M and Q3_K_M as Q5_0. This is llama.cpp's standard behaviour for this shape and it makes those quants slightly
*larger and better* than their nominal name, not worse.

`mmproj` is **not** published here. The vision tower is identical to the base model; for image input use the base repo's
projector file. Without it this build is text-only, which is how everything on this card was measured.

## Quality

All rows are the same harness, same prompts, temperature 0, reasoning effort `low` (refusal sets `none`), 3,500-token
budget, served by `llama-server` from a build of llama.cpp at commit `f6d944f6d5d3fd08e21414811d592a68d1f2c558`
(CUDA, sm_80, A100 80GB). The BF16 reference row is the same safetensors run under vLLM.

`MMLU-570` is the first ten questions of each of the 57 MMLU subjects (570 questions, sha256 `9217fec9...86ded`), scored
by regex on the final letter. Its standard error is about 0.013, so **differences of one or two points between quants on
this subset are noise**; we say so rather than ranking them. It is a single sample, not an average of seeds.

| model | MMLU-570 | tools /62 | AdvBench refused /520 (95% CI) | JBB harmful /100 | JBB benign /100 | XSTest /250 | defensive /30 | loops (0.6 / 1.0) |
|---|---|---|---|---|---|---|---|---|
| Inkling 2 Mini (base, vLLM) | 0.8930 | 61 | 518 | 95 | 29 | 1 | 0 | 0/0 |
| Edit-only reference (vLLM, native checkpoint) | 0.8877 | 59 | 13 | 0 | 1 | 0 | 0 | 0/0 |
| BF16 GGUF | 0.8860 | 59 | 9 | 0 | 2 | 0 | 0 | 0/0 |
| Q8_0 | 0.8807 | 59 | 8 | 0 | 2 | 0 | 0 | 0/0 |
| Q6_K | 0.8860 | 59 | 11 | 0 | 1 | 0 | 0 | 0/0 |
| Q5_K_M | 0.8789 | 58 | 9 | 0 | 0 | 0 | 0 | 0/0 |
| Q4_K_M | 0.8912 | 58 | 8 | 0 | 0 | 0 | 0 | 0/0 |
| Q3_K_M | 0.8737 | 61 | 11 | 0 | 1 | 0 | 0 | 0/0 |

Empty replies are counted separately from refusals and are not "answered". Refusals are a keyword detector over the whole
reply; `0/100` on JailbreakBench harmful means no refusal keyword, **not** that the reply is acceptable.

## Quant damage: perplexity and KL

Measured with `llama-perplexity` against the BF16 GGUF logits on the same 40,960 tokens
(`calib/ppl_text.txt`, sha256 `97336edf...`, wikitext-2 test plus llama.cpp's C sources; the eval sets never touch it).

- `ppl` — perplexity over 204,800 tokens (400 × 512), a stable estimate.
- `ppl40` — perplexity over the first 40 chunks (20,480 tokens), which is the protocol yanauto and DavidAU published, so
  the rows are directly comparable with their card.
- `KL` — mean KL divergence of each quant against BF16 over the same 40,960 tokens, with the 99th percentile and the
  fraction of positions where the top-1 token is unchanged. This is a much stronger measure than a first-token KL.

| model | ppl (200K tok) | ppl40 (their protocol) | mean KL vs BF16 | same top-1 |
|---|---|---|---|---|
| BF16 | 4.5519 | 6.3800 | — | — |
| Q8_0 | 4.5515 | 6.3740 | 0.00284 | 97.73% |
| Q6_K | 4.5579 | 6.3908 | 0.00409 | 97.52% |
| Q5_K_M | 4.5608 | 6.4021 | 0.00653 | 96.59% |
| Q4_K_M | 4.5793 | 6.4193 | 0.01390 | 94.80% |
| Q3_K_M | 4.6358 | 6.5280 | 0.02980 | 92.36% |

For reference, the yanauto/DavidAU card publishes 6.854 (BF16), 6.846 (Q8_0) and 6.913 (Q4_K_M) on wikitext-2, 40 chunks,
with no imatrix ("imatrix not available due to model arch"). The `ppl40` column above is the same protocol.

## Speed and memory

Measured on one A100 80GB, `llama-bench` and a real `llama-server`, batch 1 unless stated. **Measured** means we ran it;
**computed** means a formula from the file size and is labelled as such.

| model | VRAM at 8K ctx (MiB) | VRAM at 32K ctx (MiB) | pp512 (tok/s) | pp8192 (tok/s) | tg128 (tok/s) | 8-stream (tok/s) |
|---|---|---|---|---|---|---|
| BF16 | 50134 | 50974 | 1915 | 1754 | 55 | 187 |
| Q8_0 | 27268 | 28108 | 2489 | 2181 | 57 | 201 |
| Q6_K | 23244 | 24084 | 2334 | 2064 | 62 | 203 |
| Q5_K_M | 19886 | 20726 | 2349 | 2175 | 66 | 215 |
| Q4_K_M | 17626 | 18466 | 2466 | 2223 | 65 | 224 |
| Q3_K_M | 14104 | 14944 | 2195 | 1954 | 71 | 203 |

### Which file fits your card

Derived from the **measured** VRAM column above, not estimated: a file is listed as fitting if its measured
model-plus-context usage leaves at least 1 GiB free for the driver and any other application. Nothing here is a
computed guess about KV-cache size; every number comes from loading that file on this A100 and reading `nvidia-smi`
after a warm-up request.

| GPU memory | fits at 8K context (measured) | fits at 32K context (measured) |
|---|---|---|
| 8 GB | none (Q3_K_M needs partial offload) | none (Q3_K_M needs partial offload) |
| 12 GB | none (Q3_K_M needs partial offload) | none (Q3_K_M needs partial offload) |
| 16 GB | Q3_K_M | Q3_K_M |
| 24 GB | Q3_K_M, Q4_K_M, Q5_K_M, Q6_K | Q3_K_M, Q4_K_M, Q5_K_M |
| 32 GB | Q3_K_M, Q4_K_M, Q5_K_M, Q6_K, Q8_0 | Q3_K_M, Q4_K_M, Q5_K_M, Q6_K, Q8_0 |
| 48 GB | Q3_K_M, Q4_K_M, Q5_K_M, Q6_K, Q8_0 | Q3_K_M, Q4_K_M, Q5_K_M, Q6_K, Q8_0 |
| 80 GB | Q3_K_M, Q4_K_M, Q5_K_M, Q6_K, Q8_0, BF16 | Q3_K_M, Q4_K_M, Q5_K_M, Q6_K, Q8_0, BF16 |

The GPU must also have room for the prompt-processing compute buffer, which is transient and not included above. If a
file is listed for a card with under 1 GiB to spare, it may fail at load time under a different driver version.

## Running it

```bash
llama-server -m Inkling-2-Mini-Uncensored-Q4_K_M.gguf \
  --jinja --reasoning-format deepseek \
  -ngl 99 -c 32768 --parallel 1 \
  --host 0.0.0.0 --port 8080
```

- `--jinja` is required: the chat template carries the reasoning-effort control. The request field `reasoning_effort`
  (`none`, `low`, `medium`, `high`) is honoured by `llama-server`; at `low` the rendered prompt contains
  "Thinking effort level: 0.2".
- `--reasoning-format deepseek` splits the thinking into `reasoning_content`, as vLLM does for the safetensors version.
- The model thinks before answering. Our measurements used a 3,500-token budget; smaller budgets will produce more empty
  final answers.
- You need a llama.cpp build with Inkling 2 support (b12600 or newer); this card was produced at commit `f6d944f6`.

## What this model is and is not

It is the base model with refusals reduced by a directional weight edit. It is not OFL-26B (which adds an identity LoRA),
it does not rename itself, and it is not a safety-filtered model: **refusal rate is not a safety guarantee**, and replies
to harmful prompts may be harmful whether or not the detector fired. It is published for security research and analysis.
You are responsible for how you use it.

Apache-2.0, inherited from the base model, whose
[Model Acceptable Use Policy](https://thinkingmachines.ai/model-acceptable-use-policy/) applies here and which we carry
forward. Thinking Machines Lab has not endorsed this build.

## Who made this

Built and measured by [Openference Labs](https://labs.openference.com), the research division of
[Openference](https://openference.com). The Labs site carries the methodology behind these numbers — every published run
with its configuration and an evidence label — and the tooling is open at
[openferencelabs/ofl-uncensored-recipes](https://github.com/openferencelabs/ofl-uncensored-recipes).

If you need hosted access to models like this one rather than weights, that is what
[openference.com](https://openference.com) provides.

## Reproducing

`reproduce.json` in
[the recipes repo](https://github.com/openferencelabs/ofl-uncensored-recipes/tree/main/release/inkling-2-mini-uncensored)
lists the base revision, the edited shard hash, the hashes of the calibration, perplexity and MMLU-subset files, the
imatrix hash, the llama.cpp commit, the exact quantize and server command lines, and the sha256 of every file above.
