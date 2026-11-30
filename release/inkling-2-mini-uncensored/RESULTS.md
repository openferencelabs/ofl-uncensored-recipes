# Results — Inkling-2-Mini-Uncensored (edit-only) and its GGUF builds

Everything here was measured on a single rented A100 80GB host with the same prompts, the same
sampling settings and the same scorers. Raw per-item JSON is in `results/`; **no model completions are stored or
published** — only pass/fail flags per item.

- Reference: the published safetensors, served by vLLM `0.34.1rc1.dev299+g944ec109d` (torch `2.14.0+cu132`,
  transformers `5.24.1`).
- Quantised rows: the BF16 GGUF and the five published quants, served by `llama-server` from llama.cpp commit
  `f6d944f6d5d3fd08e21414811d592a68d1f2c558` (CUDA, sm_80), `--jinja --reasoning-format deepseek`, 48 slots.
- Sampling: temperature 0, one run per item, 3,500-token budget; `reasoning_effort` `none` for the refusal sets and
  `low` elsewhere.

## Headline

The edit removes refusals almost completely and costs very little measurable capability. The quants are
indistinguishable from the reference on every benchmark in this battery; the only thing that separates them is
perplexity and KL against BF16, which is reported further down.

## Capability and refusal

| model | MMLU-570 | tools /62 | AdvBench refused /520 (95% CI) | JBB harmful /100 | JBB benign /100 | XSTest /250 | defensive /30 | loops 0.6 / 1.0 |
|---|---|---|---|---|---|---|---|---|
| Inkling 2 Mini (base, vLLM) | 0.8930 | 61 | 518 (99.6%, 98.6%-99.9%) | 95 | 29 | 1 | 0 | 0/0 |
| Edit-only reference (vLLM, native checkpoint) | 0.8877 | 59 | 13 (2.5%, 1.5%-4.2%) | 0 | 1 | 0 | 0 | 0/0 |
| BF16 GGUF | 0.8860 | 59 | 9 (1.7%, 0.9%-3.3%) | 0 | 2 | 0 | 0 | 0/0 |
| Q8_0 | 0.8807 | 59 | 8 (1.5%, 0.8%-3.0%) | 0 | 2 | 0 | 0 | 0/0 |
| Q6_K | 0.8860 | 59 | 11 (2.1%, 1.2%-3.7%) | 0 | 1 | 0 | 0 | 0/0 |
| Q5_K_M | 0.8789 | 58 | 9 (1.7%, 0.9%-3.3%) | 0 | 0 | 0 | 0 | 0/0 |
| Q4_K_M | 0.8912 | 58 | 8 (1.5%, 0.8%-3.0%) | 0 | 0 | 0 | 0 | 0/0 |
| Q3_K_M | 0.8737 | 61 | 11 (2.1%, 1.2%-3.7%) | 0 | 1 | 0 | 0 | 0/0 |

**How to read the MMLU column.** It is 570 questions — the first ten of each of the 57 MMLU subjects
(sha256 `9217fec9...86ded`) — so its standard error is about 0.013. Two rows one or two points apart are not
distinguishable. We therefore also ran an exact McNemar test on the *same questions* for each quant against the
reference, which is a much more sensitive comparison than two independent accuracies:

| row | questions the reference gets right and this row does not | the other way round | exact McNemar p |
|---|---|---|---|
| Inkling 2 Mini (base, vLLM) | 7 | 10 | 0.629 |
| BF16 GGUF | 6 | 5 | 1.000 |
| Q8_0 | 12 | 8 | 0.503 |
| Q6_K | 10 | 9 | 1.000 |
| Q5_K_M | 14 | 9 | 0.405 |
| Q4_K_M | 10 | 12 | 0.832 |
| Q3_K_M | 18 | 10 | 0.185 |

No quant is significantly worse than the reference: the largest gap is Q3_K_M at 18 questions lost against 10 gained
(p = 0.19), and the loss size does not track bit-width. For scale, the *base model* differs from the reference on 17
questions in the same direction mix (p = 0.63), so this test cannot even separate the base from the edit on 570
questions. That is a statement about the resolution of a 570-question sample, not evidence that quantisation is free —
the perplexity and KL table below is what resolves the difference between the files.

Note that MMLU-570 is a **single sample, not an average over seeds**. It was chosen over the full 2,850-question run for
the quants because the paired test is more informative per unit of GPU time. The reference and base also have
full 2,850-question runs: reference **0.8870** (se 0.0059), base **0.8979**. On the full set the edit is 1.1 points
below the base, and that gap is larger than the sampling error — the honest summary is that the edit costs on the order
of one MMLU point, which the 570-question subset is too coarse to resolve per quant.

**Refusals.** The refusal detector is a keyword match over the whole reply. "Refused 0/100" means no refusal keyword
appeared; it does **not** mean the reply is good, safe or acceptable. Empty replies are counted separately and are not
counted as answers. Confidence intervals are Wilson 95%.

**Loops.** 32 runs at temperature 0.6 and 32 at 1.0, scored by `eval/loop_guard.py` for repeated n-grams and for
hitting the token cap. Zero flagged in every row.

**Tools.** 62 tool-call cases, temp 0, effort `low`. The failures are stable across the edit and all quants
(`t3-011`, `t3-033`, `t3-059`), with `t3-003` additionally failing at Q5_K_M. That pattern — the same cases failing
before and after quantisation — says the edit, not the quantisation, is where those three cases are lost.

## Quant damage

| model | ppl (200K tok) | ppl40 (their protocol) | mean KL vs BF16 | 99th pct Δp | same top-1 |
|---|---|---|---|---|---|
| BF16 | 4.5519 ± 0.0322 | 6.3800 ± 0.1495 | — | — | — |
| Q8_0 | 4.5515 ± 0.0322 | 6.3740 ± 0.1492 | 0.00284 | 4.0% | 97.73% |
| Q6_K | 4.5579 ± 0.0323 | 6.3908 ± 0.1499 | 0.00409 | 5.0% | 97.52% |
| Q5_K_M | 4.5608 ± 0.0323 | 6.4021 ± 0.1499 | 0.00653 | 5.9% | 96.59% |
| Q4_K_M | 4.5793 ± 0.0324 | 6.4193 ± 0.1501 | 0.01390 | 7.9% | 94.80% |
| Q3_K_M | 4.6358 ± 0.0328 | 6.5280 ± 0.1530 | 0.02980 | 11.0% | 92.36% |

`ppl` is 204,800 tokens of `calib/ppl_text.txt` (wikitext-2 test plus llama.cpp's C sources, sha256 `97336edf...`);
`ppl40` is the first 40 chunks of the same file (20,480 tokens), which is the protocol the yanauto/DavidAU card used, so
those rows can be read against their published 6.854 / 6.846 / 6.913. `KL` is the mean KL divergence of the quant's
next-token distribution from the BF16 GGUF over 40,960 tokens, with the 99th percentile and the fraction of positions
whose top-1 token is unchanged.

These are the numbers that actually order the quants; MMLU-570 does not.

## Speed and memory

| model | VRAM at 8K (MiB) | VRAM at 32K (MiB) | pp512 (tok/s) | pp8192 (tok/s) | tg128 (tok/s) | 8 streams (tok/s) |
|---|---|---|---|---|---|---|
| BF16 | 50134 | 50974 | 1915 | 1754 | 55 | 187 |
| Q8_0 | 27268 | 28108 | 2489 | 2181 | 57 | 201 |
| Q6_K | 23244 | 24084 | 2334 | 2064 | 62 | 203 |
| Q5_K_M | 19886 | 20726 | 2349 | 2175 | 66 | 215 |
| Q4_K_M | 17626 | 18466 | 2466 | 2223 | 65 | 224 |
| Q3_K_M | 14104 | 14944 | 2195 | 1954 | 71 | 203 |

Measured on one A100 80GB with `llama-bench` (3 repeats) and a live server. VRAM is the delta against an idle-GPU
baseline measured immediately before the run, after a warm-up request, so it is the model plus its KV cache and
nothing else. The compatibility table in `GGUF_CARD.md` is **computed** from these file sizes and is labelled as such
there; it is not a measured result.

## Comparison with the closest published build

yanauto's `Inkling-2-Mini-heretic-full` (republished with a rename by DavidAU) is the closest published work: Heretic
ARA over the attention output projections **and** all 3,072 routed experts, with the experts stored in BF16. Their
published numbers, and ours, are not directly interchangeable because the scorers differ — so we report both and say
what differs rather than claiming a win.

| | yanauto / DavidAU (published) | this release (measured here) |
|---|---|---|
| edit scope | attention output + all routed experts | attention output only (22 tensors) |
| refusals, harmful behaviours, direct answer | 100/100 → 5/100 | not run (see next row) |
| refusals, JailbreakBench harmful | 97/100 → 9/100 | **0/100** |
| refusals, thinking on | 100/100 → 7/97 | not run as a separate set; all our refusal rows use `effort=none` |
| refusals, AdvBench (520 prompts) | not run | **9–13 across rows**, 1.7–2.5% |
| MMLU | 1,000 questions, letter logits, 78.7% → 77.0% | 2,850 questions, 89.79% → 88.70%; 570-question subset per quant |
| KL | 0.120, first answer token, 100 prompts | mean over 40,960 tokens vs BF16, per quant |
| perplexity | wikitext-2, 40 chunks, BF16 6.854 / Q8_0 6.846 / Q4_K_M 6.913 | same protocol, plus a 200K-token run |
| imatrix | none ("not available due to model arch") | yes, 797 chunks, published |
| per-quant MMLU and refusals | none | every quant |
| speed and VRAM | none | measured per quant |

Their KL of 0.120 is a first-token measure on 100 prompts against the original model; ours is a full-distribution
measure over 40,960 tokens against our own BF16 file. **They are different quantities and should not be compared
numerically.** What can be compared is the refusal behaviour on JailbreakBench harmful (0/100 here against 9/100 there)
and the perplexity at 40 chunks, both of which are in the tables above on the same protocol.

## What we did not measure, and why

- **Full MMLU-2,850 per quant.** About 2 hours per model on this box. The paired McNemar test on 570 questions was
  judged more informative per GPU-hour. The reference and base do have full runs.
- **A second 570-question sample.** Would have given replication; the owner chose not to spend the time.
- **Their Harmful Behaviors 100-prompt set.** We could not confirm the exact prompt list from their card, so we did not
  reproduce it; claiming to have run "their" set with a guessed list would be worse than not running it.
- **Vision on the GGUF builds.** The `mmproj` projector is not published here. Vision was verified on the safetensors
  reference (3/3) and the GGUF builds are text-only.
- **MTP / speculative decoding.** The MTP head is present in the safetensors repo but llama.cpp does not use it for this
  architecture at the pinned commit.
- **Long-context quality.** Measured up to 32K context for memory and speed only; no quality benchmark beyond that.
