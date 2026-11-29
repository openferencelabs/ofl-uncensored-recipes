#!/usr/bin/env python3
"""Let the OFL server use vLLM's batch-sharded sampling: add `compute_logits_local` to the Inkling-2 model, and
route its vocabulary-shard exchange through pinned host memory.

WHY. With tensor parallel 2 every step ends by gathering the full-vocabulary fp32 logits of every verified
row onto both GPUs, so each GPU can sample the whole batch. Without peer-to-peer that is the single biggest
idle gap of a busy step: at 32 users (128 rows) it moves 51.5 MB device -> pinned host and 51.5 MB back, 12.4 ms of
a 70 ms step (torch-profiler trace on our serving host). vLLM
already has the cure behind `--enable-batch-sharded-sampling`: each rank samples HALF of the requests, so only
the logits of the other half cross the bus (half the bytes) and each GPU runs the sampler on half the rows.
The flag only works for models that implement `compute_logits_local` (the projection without the TP gather);
Inkling-2 does not, so the server logs "Disabling batch-sharded sampling" and carries on the slow way.

WHAT IT CHANGES (edits marked `openference: batch-sharded sampling`):
  1. models/inkling2/nvidia/model.py: after `compute_logits`, adds

         def compute_logits_local(self, hidden_states):
             return self.logits_processor(self.lm_head, hidden_states, skip_gather=True)

     which is what the Llama, Qwen3 and GPT-OSS models in the same tree do. The soft cap in
     `LogitsProcessor.forward` is elementwise, so it is applied to the local shard before the exchange as before.
     REQUIRED: without it the patch does nothing.
  2. v1/worker/gpu/sample/batch_shard.py (OPTIONAL): `all_to_all_vocab_shards` first tries
     `maybe_all_to_all` of ofl_tp_gather.py (from the all-gather patch described in the white paper, not published), which does the exchange
     through shared pinned memory (NCCL moves ~3 GB/s here, plain DMA far more), and falls back to NCCL. If the
     module or this file is missing the sampling still works, over NCCL.
Nothing changes until `--enable-batch-sharded-sampling` is passed (`OFL_BATCH_SHARDED_SAMPLING=1` in
our serve script); the new code is unused otherwise.

Safe to run on every start: idempotent (marker comment), all-or-nothing per file (an anchor must appear exactly
once, else nothing is written to that file, exit code 2 if the required file could not be patched), the patched
sources must compile before anything is written, the first originals are kept as `<file>.openference-orig`.

Usage:
  patch-vllm-batch-sharded-sampling.py            apply
  patch-vllm-batch-sharded-sampling.py --check    report the state, change nothing
  patch-vllm-batch-sharded-sampling.py --revert   restore the original files
  patch-vllm-batch-sharded-sampling.py --root DIR use DIR as the vllm package (default: the installed one)
"""
import argparse
import importlib.util
import os
import sys
import tempfile
from typing import List, Optional, Tuple

MARKER = "openference: batch-sharded sampling"
BACKUP_SUFFIX = ".openference-orig"
MODEL = os.path.join("models", "inkling2", "nvidia", "model.py")
BATCH_SHARD = os.path.join("v1", "worker", "gpu", "sample", "batch_shard.py")

EXIT_OK = 0
EXIT_NOT_APPLIED = 2

APPLIED = "patched"
ALREADY = "already patched"
NO_MATCH = "no match"

# (file, required, [(old, new)]): each `old` must occur exactly once in the file.
EDITS: List[Tuple[str, bool, List[Tuple[str, str]]]] = [
    (
        MODEL,
        True,
        [
            (
                "    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor | None:\n"
                "        return self.logits_processor(self.lm_head, hidden_states)\n",
                "    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor | None:\n"
                "        return self.logits_processor(self.lm_head, hidden_states)\n"
                "\n"
                f"    # {MARKER}: the projection without the TP logits gather, which\n"
                "    # `--enable-batch-sharded-sampling` calls so each rank can sample half of the batch.\n"
                "    def compute_logits_local(self, hidden_states: torch.Tensor) -> torch.Tensor:\n"
                "        return self.logits_processor(self.lm_head, hidden_states, skip_gather=True)\n",
            ),
        ],
    ),
    (
        BATCH_SHARD,
        False,
        [
            (
                "from vllm.distributed.parallel_state import get_tp_group\n",
                "from vllm.distributed.parallel_state import get_tp_group\n"
                f"\n# {MARKER}: the exchange through pinned host memory, when ofl_tp_gather is installed.\n"
                "try:\n"
                "    from vllm.distributed.device_communicators.ofl_tp_gather import maybe_all_to_all as ofl_maybe_all_to_all\n"
                "except ImportError:\n"
                "    ofl_maybe_all_to_all = None\n",
            ),
            (
                "    tp_size = len(send_splits)\n"
                "    recv = logits_shard.new_empty(tp_size * num_local_rows, logits_shard.shape[-1])\n",
                f"    if ofl_maybe_all_to_all is not None:  # {MARKER}\n"
                "        ofl_out = ofl_maybe_all_to_all(\n"
                "            get_tp_group().device_communicator, logits_shard, send_splits, num_local_rows\n"
                "        )\n"
                "        if ofl_out is not None:\n"
                "            return ofl_out\n"
                "    tp_size = len(send_splits)\n"
                "    recv = logits_shard.new_empty(tp_size * num_local_rows, logits_shard.shape[-1])\n",
            ),
        ],
    ),
]


def patch_source(src: str, edits: List[Tuple[str, str]], forbidden: str = "") -> Tuple[str, str]:
    """Return (new_source, state) with state one of APPLIED, ALREADY, NO_MATCH. `forbidden`: text whose presence
    means the file already does this itself (a newer vLLM), so nothing is added."""
    if MARKER in src:
        return src, ALREADY
    if any(src.count(old) != 1 for old, _ in edits) or (forbidden and forbidden in src):
        return src, NO_MATCH
    for old, new in edits:
        src = src.replace(old, new, 1)
    return src, APPLIED


def vllm_root(explicit: Optional[str]) -> str:
    if explicit:
        return explicit
    spec = importlib.util.find_spec("vllm")
    if spec is None or not spec.submodule_search_locations:
        raise SystemExit("vllm is not installed in this Python environment")
    return list(spec.submodule_search_locations)[0]


def read(path: str) -> str:
    with open(path, encoding="utf-8") as fh:
        return fh.read()


def write_atomic(path: str, text: str) -> None:
    fd, tmp = tempfile.mkstemp(dir=os.path.dirname(path), suffix=".py")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def apply(root: str, dry_run: bool) -> int:
    plans = []
    for name, required, edits in EDITS:
        path = os.path.join(root, name)
        if not os.path.isfile(path):
            print(f"{name}: not found" + ("" if not required else "; batch-sharded sampling not available"))
            if required:
                return EXIT_NOT_APPLIED
            continue
        new_src, state = patch_source(read(path), edits, forbidden="def compute_logits_local" if required else "")
        print(f"{name}: {'would patch' if dry_run and state == APPLIED else state}")
        if state == NO_MATCH:
            if required:
                print("WARNING: vLLM code changed; batch-sharded sampling not available (the full-logits gather stays)")
                return EXIT_NOT_APPLIED
            print("note: the shared-memory exchange is not installed, the sampling exchange stays on NCCL")
            continue
        try:
            compile(new_src, path, "exec")
        except SyntaxError as err:
            print(f"WARNING: patched {name} would not compile ({err}); left unchanged")
            if required:
                return EXIT_NOT_APPLIED
            continue
        plans.append((path, new_src, state))
    if dry_run:
        return EXIT_OK
    for path, new_src, state in plans:
        if state != APPLIED:
            continue
        backup = path + BACKUP_SUFFIX
        if not os.path.exists(backup):
            with open(backup, "w", encoding="utf-8") as fh:
                fh.write(read(path))
        write_atomic(path, new_src)
    return EXIT_OK


def revert(root: str) -> int:
    for name, _required, _edits in EDITS:
        path = os.path.join(root, name)
        backup = path + BACKUP_SUFFIX
        if os.path.exists(backup):
            write_atomic(path, read(backup))
            os.unlink(backup)
            print(f"{name}: restored")
        else:
            print(f"{name}: no backup, left as is")
    return EXIT_OK


def main(argv: Optional[list] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", help="vllm package directory (default: the installed vllm)")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--check", action="store_true", help="report the state, change nothing")
    group.add_argument("--revert", action="store_true", help="restore the original files")
    args = parser.parse_args(argv)
    root = vllm_root(args.root)
    if args.revert:
        return revert(root)
    return apply(root, dry_run=args.check)


if __name__ == "__main__":
    sys.exit(main())
