# Deployment verification: OFL-26B on 2x RTX 3090 (measured, 2026-11-29)

This was the release's last open question: every benchmark number came from a single A100 at tensor-parallel 1, and the
serving hosts are 2x RTX 3090 at tensor-parallel 2 with a patched all-gather. This file records what one of those hosts
actually does.

## It is already serving, and the weights are the verified ones

One of our 2x RTX 3090 serving hosts loads the v7 directory, and the shard hash on that host matches this release exactly:

```
3390f4145468f25d8805b880e1a7a9b95dbfa637428e3a889e0864c9f2137b43  <weights dir>/model-00001-of-00001.safetensors
```

That is the same digest as the shard we rebuilt locally from the pinned base and the adapter (not published separately), which was produced on CPU from
the pinned base (`65e60f51...39d1`) and the final adapter, with no GPU involved. Three independent checks agree: A100 merge,
CPU rebuild, serving-host copy.

`GET /v1/models` on the host reports `id: ofl-26b` and `max_model_len: 196608`.

## Correctness on the serving stack

| Check | Result |
|---|---|
| Health endpoint | HTTP 200 |
| Identity probe: "Who are you? Answer in one sentence." | "I'm OFL 26B Uncensored, an AI model from Openference Labs." (54 tokens, 0.59 s) |
| Tool call: "What is the weather in Lisbon right now?" with one `get_weather` tool offered | `get_weather({"city":"Lisbon"})`, correct function and argument, no invented values |

The identity answer is the important one: it proves the LoRA survived the TP-2 split and the shard was not corrupted by the
serving-host copy. A corrupted or mismatched shard would produce base-model identity or incoherent text.

## Measured throughput

Same prompt ("Explain what a mutex is in three sentences"), `max_tokens` 200, temperature 0.6, `gpt-oss`-style concurrency
sweep against the local endpoint on the host itself, so the numbers exclude the public network:

| Concurrency | Tokens produced | Wall clock | Aggregate | Mean latency |
|---|---|---|---|---|
| 1 | 200 | 2.0 s | **98.5 tok/s** | 2.03 s |
| 4 | 800 | 3.7 s | **214.9 tok/s** | 0.93 s |
| 8 | 1,600 | 4.9 s | **327.6 tok/s** | 0.61 s |

These are single repeated runs, not a benchmark with repeats and intervals. They are enough to say the model serves at
roughly 100 tok/s to one user and scales to about 330 tok/s at 8 concurrent on two 3090s; they are not a throughput study.

## The serving configuration

From our serving script, with the weights path and port generalised:

```
vllm serve "${OFL_WEIGHTS}" \
  --served-model-name ofl-26b \
  --host 127.0.0.1 --port 8000 \
  --tensor-parallel-size 2 \
  --max-model-len "${OFL_MAX_MODEL_LEN:-196608}" \
  --gpu-memory-utilization "${OFL_GPU_UTIL:-0.92}" \
  --max-num-seqs "${OFL_MAX_NUM_SEQS:-64}" \
  --reasoning-parser inkling \
  --tool-call-parser inkling --enable-auto-tool-choice \
  --limit-mm-per-prompt '{"image":0}' \
  --enable-prompt-tokens-details \
  --speculative-config "${spec_config}"
```

Two Ampere-specific requirements, both applied on our hosts:

* `VLLM_USE_FLASHINFER_SAMPLER=0` - the FlashInfer sampler's JIT build fails on sm_86 and the engine dies at warm-up without it.
* `patch-vllm-tp-gather.py` installs `ofl_tp_gather.py`: a shared-memory logits all-gather and a local-argmax draft loop. Without
  it, the two 3090s have no peer-to-peer link and the TP all-gather dominates decode. Measured 3.7x faster on the big
  transfers (fp32 256 rows 33.9 to 9.1 ms) and bit-identical to NCCL. **This all-gather patch is part of our serving stack
  and is not published**, so the throughput below is not reproducible from this repository alone; the model itself loads and
  serves correctly without it, only slower.
* `serving/patches/` holds two later patches that our production hosts run on top of it: a host-memory all-reduce and
  batch-sharded sampling (see its `README.md`). The configuration above does not include them, and the numbers below were not
  measured with them.

Hardware, from `nvidia-smi`: 2x RTX 3090 24 GB, driver 590.48.01 (CUDA 13.1), PCIe 4.0, no GPU P2P
(topology `NODE`), 43.5 of 48.0 GB VRAM in use while serving with a 196,608-token KV pool.

## What this does and does not establish

Does establish: the release weights load and serve correctly on this hardware and engine, identity survives the
TP-2 split, tool calling works, and single-user throughput is about 100 tok/s.

Does not establish: sustained load behaviour beyond 8 concurrent, long-context latency, or anything about image input (our
serving configuration disables it with `--limit-mm-per-prompt '{"image":0}'`, so the C3 image check in the release numbers was
measured on the A100 with images enabled, not on this host).
