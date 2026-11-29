# Serving patches

Three files that patch vLLM for a two-GPU tensor-parallel server with no GPU peer-to-peer link (two RTX 3090 cards over PCIe).
They are what we run now on the serving hosts described in `DEPLOYMENT_2x3090.md`.

| file | what it does |
|---|---|
| `ofl_host_allreduce.py` | Two-rank all-reduce through pinned host memory (one zero-copy kernel), used instead of NCCL for small bf16/fp16 tensors. |
| `patch-vllm-host-allreduce.py` | Installs that module into vLLM and hooks `CudaCommunicator.all_reduce`. Does nothing unless `OFL_HOST_AR=1` is set. |
| `patch-vllm-batch-sharded-sampling.py` | Adds `compute_logits_local` to the Inkling-2 model so vLLM's `--enable-batch-sharded-sampling` works. |

## What these are not

The throughput table in the white paper was measured with an earlier patch, a tensor-parallel **all-gather** (3.7x faster on the
256-row transfer). That patch (`ofl_tp_gather.py` and its installer) is **not published**. The files here are the two later
patches that we run in addition to it, and **the paper's table was not re-measured with them.** As written, neither installer requires
the all-gather patch (the sampling patch falls back to NCCL when it is absent), but we have only run them together with it, so
we have not verified either one on its own.

## Using them

- They patch a specific vLLM build. The one we pin is `vllm==0.34.1rc1.dev299+g944ec109d` (see `stack/requirements.lock` in the code repository).
- Each installer is idempotent and all-or-nothing: if vLLM's code no longer matches, it writes nothing, prints a warning and exits with code 2.
- `--check` reports the state and changes nothing; `--revert` removes the edit.
- The kernel in `ofl_host_allreduce.py` is compiled once with nvcc for the local GPU (`python ofl_host_allreduce.py --build`).

In the Hugging Face repository, `serving/vast-provision-extra.tar.xz` is the same three files in one archive, the form our automated deployment downloads.
No warranty; Apache-2.0, like the rest of this repository.
