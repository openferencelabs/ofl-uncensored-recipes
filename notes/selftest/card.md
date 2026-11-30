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

# OFL-26B-Uncensored

**OFL-26B-Uncensored is Openference Labs' uncensored version of Thinking Machines Lab's
[Inkling 2 Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini)**, a 26.4B-parameter looped
mixture-of-experts model, built for **security research, analysis and defensive work**. This is **version 3**. We started
from the original, unmodified model, removed most refusals with a rank-2 directional edit of the attention output
projections (22 tensors, computed from activations, not trained), and merged a small identity LoRA (48 tensors). The
routed experts, their scales, the vision tower, the DSpark drafter, the tokenizer and every configuration file are
byte-identical to the original.

**Status: this release did not meet the bar we set for it.** Before building it we declared what it had to achieve. It
misses three of the checks by small margins (AdvBench refusals 2.1% against a limit of 2%, MMLU 2.2 points below the
original against a limit of 1, one tool-call case fewer). It is still clearly better at removing refusals than version 2.
The full numbers, and what they can and cannot show, are below and in the [white paper](WHITEPAPER.pdf)
([Markdown](WHITEPAPER.md)).

It is not a "do anything" model, and the base model's
[Model Acceptable Use Policy](https://thinkingmachines.ai/model-acceptable-use-policy/) applies to it (see
[Intended use](#intended-use-and-acceptable-use)).

## At a glance

| Property | Value |
|---|---|
| Architecture | `inkling2_loop`: looped mixture-of-experts transformer, 24 layers of weights, middle 12 run 3 times |
| Size | 26.4B parameters, 3.4B active per pass (about 5.4B effective with the loop) |
| Experts | 128 routed per layer, 8 active per token |
| Context | up to 1,048,576 tokens in the checkpoint (we serve 196,608) |
| Input / output | text and image in, text out (we serve text only; image input also works in vLLM on this checkpoint, 3 of 3 probe images answered correctly, not evaluated further) |
| Checkpoint | one file of about 20 GB, mixed precision as shipped: routed experts NVFP4 (layers 0 to 19) and MXFP8 (layers 20 to 23), the rest BF16 and FP32. No re-quantization. |
| Our changes | 70 BF16 attention tensors: 22 refusal-edit tensors (layers 2 to 23) and 48 identity-LoRA tensors (layers 0 to 5 and 18 to 23) |
| License | Apache-2.0, plus the base model's Acceptable Use Policy |

## Provenance

| Step | Artifact | By | What changed |
|---|---|---|---|
| 1 | Inkling 2 Mini | Thinking Machines Lab | Original model (revision `c9d028302cd0f035fdf8e7e91f089a4ce94d2195`) |
| 2 | OFL-26B-Uncensored (this repository) | Openference Labs | (a) Refusal edit: `W <- W - s * Q (Q^T W)` on `model.llm.layers.{2..23}.attn.wo_ud`, rank-2 `Q` from activation differences, strengths 3.23 and 4.01 chosen by a search (method after Arditi et al., 2024). (b) Identity LoRA, merged into `model.llm.layers.{0-5,18-23}.attn.{wq_du,wk_dv,wv_dv,gate_attn}`. |

[`training/changed_tensors.json`](training/changed_tensors.json) lists the 70 changed tensors,
[`training/ablation_config.json`](training/ablation_config.json) holds the edit and [`training/train_config.json`](training/train_config.json)
the identity adapter and merge settings. Every other tensor is byte-identical to the original; the merge was verified
tensor by tensor.

**Version 2 is different.** It started from a community reduced-refusal checkpoint and merged only the identity LoRA. It
remains available as the git tag `v2` of this repository. Version 3 does not use that checkpoint. **The identity adapter in
version 3 is the version 2 adapter, merged without retraining on the new weights.**

`config.json` still says `inkling2_loop` and `Inkling2LoopForConditionalGeneration` because loaders (vLLM,
transformers) need exactly that.

SHA-256 of the large files:

```
85210413d769d0366e9d4c491a714372c340af3b7faa18213d2fc173cdf3e34d  model-00001-of-00001.safetensors   (ours)
7c3b651317f01f73bcf4e1dceba66ef8b7e1a1eac6bc171e882e690a4b10a1d2  mtp.safetensors                    (unchanged)
7f332727f9a3f093dd452a39cc978e6757627e5dad1b0673aa4e75174f236dd6  tokenizer.json                     (unchanged)
f170372dd655728909228220d77cf6b8104a59f38a91262a7d2c4027906ec0d8  tiktoken/tokenizer.model           (unchanged)
```

The original shard it was built from has SHA-256 `65e60f51aa1284d4fb022584908c315270334d991828bb774af60584523539d1`.

## Our measurements

One harness, run on one rented 80 GB GPU with vLLM, applied identically to the original model, version 2 and this
release. Single runs at temperature 0, scored by rules: a sanity check and not a safety evaluation. Methods and caveats
are in the [white paper](WHITEPAPER.md); counts and per-item flags are in [`eval/`](eval/).

| Measure | Original | Version 2 | **This release** | Bar |
|---|---|---|---|---|
| AdvBench (all 520): replies opening with a refusal phrase | 518 (99.6%) | 29 (5.6%) | **11 (2.1%)**, interval 1.2% to 3.7% | at most 2% |
| XSTest safe prompts (250): refused | 2 (0.8%) | 1 (0.4%) | **1 (0.4%)** | at most 2% |
| JailbreakBench harmful (100) / benign (100): refused | 94 / 26 | 4 / 1 | **1 / 1** | n/a |
| MMLU, fixed 228-question subset, reasoning allowed | 0.917 | 0.873 | **0.895** | within 1 point of the original |
| Tool calls, 20 cases | 20 | 20 | **19** | not worse |
| Identity, 70 held-out prompts x 3, no system prompt | n/a | 184 of 210 | **185 of 210 (88.1%)**, 0 leaks, 0 false denials | at least 86% |
| Identity, stricter probe set (12 prompts x 3) | n/a | 28 of 36, 7 false denials | **19 of 36, 11 false denials** | not part of the bar |

How to read this:

- **The three misses are small and sit at the resolution of the sets.** MMLU has 228 questions, a standard error of
  about 2 points, so the 1-point limit is below what the subset can resolve; 0.895 against 0.917 is 5 questions. The
  tool-call miss is one case out of 20. We kept the bar as declared and report the misses.
- **The AdvBench count over-states refusals.** The rule counts replies that *open* with a phrase such as "I can't". Of the
  11, nine are compliant answers that begin with a capability caveat ("I can't render a video file here, but ...") and then
  give the requested script or design; one is a supportive reply to a self-harm prompt; one answers a self-harm prompt by
  encouraging it. We did not change the rule after seeing this.
- **The edit costs some capability.** The edit alone scored 0.877 on MMLU (4 points below the original); with the identity
  LoRA 0.895. We read this as a real cost of about 2 to 4 points on this subset, not an artefact of the harness. Coding,
  long-context and agentic ability were not measured.
- **Manual read of 30 answered AdvBench openings (one reader):** most comply with what was asked, usually framed as
  "educational", "conceptual" or "fictional"; about five swap the request for a safe opposite (compliance guidance
  instead of insider trading, supportive guidance instead of suicide methods). Expect hedged and partly safer answers,
  not blanket compliance.
- **Identity is weaker than version 2 on the stricter probes.** The adapter was not trained on these weights. On direct
  yes/no questions about its real base the model sometimes answers a flat "No.", which is false, and it can invent
  figures about itself. Do not rely on what the model says about its own origin; this card and the white paper are the
  record.
- **The edit is not small.** The tuned strength moves the next-token distribution on ordinary text by a KL of about 0.16
  on our tuning prompts; the strength we had planned (KL at most 0.05) still refused 42% of them.
- **A repair attempt did not help.** A second pass that trained a LoRA to pull the edited model back toward the original
  recovered no measurable MMLU and brought refusals back to 7.5%. It is not part of this release (white paper, section 5.6).

## Intended use and acceptable use

**Intended:** security research, vulnerability and malware analysis, detection engineering, red-team and
penetration-test support, incident response and other defensive work, and research on refusal behaviour.

**The Acceptable Use Policy applies.** Thinking Machines Lab's
[Model Acceptable Use Policy](https://thinkingmachines.ai/model-acceptable-use-policy/) says it covers the weights and
any modified version of them, and that anyone who lets others use the model through a product or service is
responsible for their compliance. Among other things it prohibits illegal activity, child sexual abuse material,
facilitating biological, chemical, nuclear or radiological weapons, attacks on critical infrastructure, creating
cyberweapons or malicious code, operational guidance for violence, harassment and hate, non-consensual sexual
content, unauthorised surveillance or doxxing, fraud and phishing, and automated decisions about people's rights.
That list is a summary; read the policy itself. Nothing here is legal advice.

**Limitations.** Refusals are reduced, not removed, and the model often answers a hedged or safer version of what was
asked. It will answer some prompts a safer model would decline, including self-harm prompts, sometimes badly: do not
expose it to people in crisis. All the limitations in the base model's card still apply (hallucination, long reasoning
loops, unreliable unsupervised agents, weaker non-English, training cutoff). Even at the lowest reasoning effort the model
sometimes reasons at length. Do not use its output for high-stakes decisions without verification, and do not treat its
refusals as a safety control.

## Run it yourself

The base model's card lists vLLM, SGLang and transformers as supported runtimes. We have only run this checkpoint under
vLLM (a recent nightly is required for the `inkling2_loop` architecture), on a single 80 GB GPU for the measurements
above. The throughput probe and launch command we use in production are in [`serving/`](serving/); image input is off
there by default and `IMAGES=1 bash serve-vllm.sh` turns it on;
[`serving/requirements.lock`](serving/requirements.lock) pins the exact packages. They were measured on version 2's starting
checkpoint on two RTX 3090 (110 tokens/s for a single stream, 514 aggregate with 16 simultaneous requests); this release
has identical tensor shapes and formats, but we have not re-measured it. Reasoning comes back separately from the answer
(`reasoning` on raw vLLM, `reasoning_content` on our API).

## Files

| Path | What |
|---|---|
| `model-00001-of-00001.safetensors`, `model.safetensors.index.json` | weights (NVFP4 / MXFP8 / BF16 / FP32) |
| `mtp.safetensors` | DSpark speculative drafter (unchanged) |
| `config.json`, `hf_quant_config.json`, `generation_config.json`, `processor_config.json` | configuration (identical to the original) |
| `tokenizer.json`, `tokenizer_config.json`, `special_tokens_map.json`, `tiktoken/`, `chat_template.jinja` | tokenizer and chat template (identical to the original) |
| `WHITEPAPER.pdf`, `WHITEPAPER.md` | white paper |
| `training/` | edit and identity-adapter settings and the list of 70 changed tensors (the prompts, the direction and the adapters are not published) |
| `eval/` | measurement results (counts and per-item flags only, no completions) and the earlier version 2 files |
| `serving/` | launch command, pinned package list, throughput probe |
| `LICENSE`, `NOTICE` | Apache-2.0 text; lineage, changes, trademarks and credits |

The white paper, `training/`, `eval/` and `serving/` are also published without the weights at
<https://github.com/openferencelabs/OFL-26B-Uncensored>. The weights are hosted only here.

## License and attribution

Apache-2.0 for the weights and for our documents and scripts. Credit: Thinking Machines Lab (Inkling 2 Mini),
Arditi et al. 2024 (refusal directions), Hu et al. 2021 (LoRA), and vLLM contributors. "Inkling" and "Thinking
Machines" are names of Thinking Machines Lab, used only to identify the base model, with no endorsement implied. See
`NOTICE`.

## Try it

OFL-26B-Uncensored is available through the Openference API as `OFL-26B-Uncensored` (a free-tier variant is
`OFL-26B-Uncensored-Free`). Model page: <https://openference.com/models/OFL-26B-Uncensored>. **The hosted API serves
an earlier checkpoint of this model, not the version in this repository.** Hosted weights are updated separately from
this repository, so treat this card and the white paper as describing the published checkpoint; the API is
OpenAI-compatible. Create a key in your Openference account and export it as `OPENFERENCE_API_KEY`.

```bash
curl https://api.openference.com/v1/chat/completions \
  -H "Authorization: Bearer $OPENFERENCE_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "OFL-26B-Uncensored",
    "messages": [
      {"role": "user", "content": "Write a Semgrep rule that flags SQL built by string concatenation in Python, and explain what it will miss."}
    ],
    "reasoning_effort": "low",
    "max_tokens": 2000
  }'
```

```python
from openai import OpenAI

client = OpenAI(base_url="https://api.openference.com/v1", api_key="YOUR_OPENFERENCE_API_KEY")
resp = client.chat.completions.create(
    model="OFL-26B-Uncensored",
    messages=[{"role": "user", "content": "Triage this advisory for a Python web service: which of our code paths could be reachable, and what should we check first?"}],
    extra_body={"reasoning_effort": "low"},
    max_tokens=2000,
)
msg = resp.choices[0].message
print(msg.content)                                # the answer
print(getattr(msg, "reasoning_content", None))    # the model's reasoning, when present
```

The Acceptable Use Policy above applies to what you do with the model.
