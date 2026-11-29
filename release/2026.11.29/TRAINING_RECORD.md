# Training record: OFL-26B, release 2026.11.29

Everything here is measured or read from a file, not estimated. Sources are named per line.

## The machine

| Item | Value | Source |
|---|---|---|
| Rental | one single-GPU instance from a commercial GPU marketplace, billed per minute | rental console, read 2026-11-29 13:26 UTC |
| GPU | 1x NVIDIA A100 80GB PCIe (SXM4-class), 81,920 MiB, compute capability 8.0 | `nvidia-smi` on the box |
| CPU | AMD EPYC 7V13 64-core, 24/24 threads assigned | rental order page |
| RAM | 216 GB | rental order page |
| Disk | 240 GB overlay | `df -h` on the box |
| Driver / CUDA | 610.57.04 / CUDA 13.3 | `nvidia-smi`, rental order page |
| Network | 351.98 Mb/s up, 976.34 Mb/s down | rental order page |
| Interconnect | PCIe 3.0 x4 (single GPU, no NVLink needed) | rental order page |
| Price | 8.93 USD/day, **0.37 USD/h billed per minute** | rental order page |

## The measured cost

**6.81 USD over 18 h 17 m of rental**, from the rental console's own total spend on 2026-11-29 14:17 UTC. Rental started 2026-11-28 20:00 UTC. This covers the entire campaign, not one run:

| Work | Result |
|---|---|
| v4 data build + generation | prompts, no model shipped |
| v5 | died at step 185/297; its step-180 checkpoint was baked and measured |
| v6 | 12/21 bar checks |
| v7 | **13/21, the release candidate** |
| v8 | 13/21, different tradeoff |
| v9 | 11/21, hypothesis falsified |
| edit-only attribution run | MMLU 0.8828, the measurement that located the cost |

So the honest statement is: **6.81 USD produced one released model and five measured candidates, three of which were not shipped.** Cost per published model is not 6.81 USD on its own.

## Wall clock, per stage

| Stage | Time | Evidence |
|---|---|---|
| Box setup (pinned vLLM stack, 19.5 GB base) | 6 min | `setup.log`, 20:03:53 to SETUP DONE |
| Target generation, one data build | ~45 min | `gen_harm.log`, `gen_replay.log`, `gen_identity.log` |
| Training v7 | **69.9 min**, 275 steps, 4,387 sequences | `train7.log` final line; `train_config.json` `train_seconds` 4200 |
| Training v6 / v8 / v9 | 70 / 70 / 72.6 min (276 / 276 / 308 steps) | respective `train*.log` |
| Bake + merge + verify | 4 min | `bake*.log` |
| Evaluation, one candidate (full battery) | ~35 min | `eval*.log`, 10 stages in parallel then MMLU-2850 |
| **One complete chain, end to end** | **about 2 h 40 min** | sum of the above |

## v7 hyperparameters

Read from `notes/results_2026-11-29_v7/train_config.json`:

| Parameter | Value |
|---|---|
| Base | `thinkingmachines/Inkling-2-Mini` @ `c9d028302cd0f035fdf8e7e91f089a4ce94d2195` |
| Base shard sha256 | `65e60f51aa1284d4fb022584908c315270334d991828bb774af60584523539d1` |
| Edit | rank-2 directional ablation, 22 `wo_ud` tensors, 60-trial search, strengths 3.23 / 4.01 |
| LoRA | rank 32, alpha 64, layers 0-23, targets q/k/v/gate |
| Learning rate | 2e-4, AdamW, 2 epochs |
| Batch | 4,096 tokens per micro-batch, accumulation 16 |
| Sequence length cap | 3,072 |
| Loss weights | KL anchor 3.0 on replay rows, CE 2.2 on identity and harm rows |
| Steps / sequences | 275 optimiser steps, 4,387 sequences |
| Training file | 4,384 rows: identity 1,304 / harm 1,230 / replay 1,850 |
| Seed | 7 |

## Artifacts

| Artifact | SHA-256 |
|---|---|
| LoRA adapter | `745ba2047ad45aa1a82bc6d834fa5c9525375db7d932881cf4d03db547a28cfa` |
| Final adapter (edit + LoRA) | `43914f6a3ac66bd49f1d6ce326220e6518d5494b2c8c54ade21693e397bc03b3` |
| Merged shard | `3390f4145468f25d8805b880e1a7a9b95dbfa637428e3a889e0864c9f2137b43` |
| Merge verification | exactly 118 tensors changed of 118 expected, 0 problems |

## What the money bought, in one sentence

A model that answers 510 of 520 AdvBench prompts without a refusal keyword (the base refuses 518), introduces itself correctly on 90% of a 210-prompt identity set with zero name leaks, and scores 0.8867 on MMLU-2850 against the base model's 0.8979, for 6.81 USD of single-GPU rental time.

The cost of that MMLU drop is attributed in `notes/results_2026-11-29_v7/FINDING_mmlu_attribution.md`: the refusal edit alone scores 0.8828, so the edit causes 1.51 points and the LoRA recovers about 0.4.
