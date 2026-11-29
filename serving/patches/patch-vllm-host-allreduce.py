#!/usr/bin/env python3
"""Install the host-memory TP-2 all-reduce (ofl_host_allreduce.py) into the OFL vLLM server.

WHY. No GPU peer-to-peer, so NCCL's all-reduce stages through host memory: ~38 us for one decode token, ~172 us for
a 32-user step, 104 times per step (18 ms of a 70 ms step at 32 users). ofl_host_allreduce.py does the same sum with
one zero-copy kernel through pinned shared memory. Measured on our 2 x RTX 3090 serving hosts; the optimisation log behind these numbers is not published.

WHAT IT CHANGES (one edit, marked `openference: host all-reduce`, plus one new file):
  1. copies ofl_host_allreduce.py (next to this script) to vllm/distributed/device_communicators/;
  2. cuda_communicator.py: CudaCommunicator.all_reduce first tries maybe_all_reduce (bf16/fp16, <= 16 MiB by default, two ranks);
     everything else falls through to the stock path unchanged.
The hook does nothing unless OFL_HOST_AR=1 is in the server's environment (/workspace/.env), so installing the patch
is harmless; our serve script applies it with --build-extension only when OFL_HOST_AR=1, so the CUDA kernel is compiled
before the server starts (one-off, ~2 minutes) instead of inside it.

Safe to run on every start: idempotent; all-or-nothing (if vLLM's code no longer matches, nothing is written, a
warning is printed, exit code 2, and the server starts with the stock all-reduce); the patched source must compile
first. Revert removes exactly the two added pieces (it does not restore a backup, so it composes with
the all-gather patch described in the white paper, which is not published and edits the same file).

Usage:
  patch-vllm-host-allreduce.py                    apply
  patch-vllm-host-allreduce.py --check            report the state, change nothing
  patch-vllm-host-allreduce.py --revert           remove the edit and the module
  patch-vllm-host-allreduce.py --root DIR         use DIR as the vllm package (default: the installed one)
  patch-vllm-host-allreduce.py --build-extension  also compile the kernel now (needs torch + nvcc; a failure only warns)
"""
import argparse
import importlib.util
import os
import subprocess
import sys
import tempfile

MARKER = "openference: host all-reduce"
BACKUP_SUFFIX = ".openference-ar-orig"
MODULE = "ofl_host_allreduce.py"
MODULE_DIR = "distributed/device_communicators"
COMMUNICATOR = f"{MODULE_DIR}/cuda_communicator.py"

EXIT_OK, EXIT_NOT_APPLIED = 0, 2

IMPORT_LINE = f"from .ofl_host_allreduce import maybe_all_reduce as ofl_maybe_all_reduce  # {MARKER}\n"
HOOK = (
    f"        ofl_ar_out = ofl_maybe_all_reduce(self, input_)  # {MARKER}\n"
    "        if ofl_ar_out is not None:\n"
    "            return ofl_ar_out\n"
)

# (old, new): `old` must occur exactly once; `new` carries the marker. Reverting removes IMPORT_LINE and HOOK, which
# is what lets this patch coexist with patch-vllm-tp-gather.py (it adds its own import line after the same anchor).
EDITS = [
    (
        "from .base_device_communicator import DeviceCommunicatorBase\n",
        "from .base_device_communicator import DeviceCommunicatorBase\n" + IMPORT_LINE,
    ),
    (
        "    def all_reduce(self, input_):\n        fi_ar_comm = self.fi_ar_comm\n",
        "    def all_reduce(self, input_):\n" + HOOK + "        fi_ar_comm = self.fi_ar_comm\n",
    ),
]


def vllm_root(explicit):
    if explicit:
        return explicit
    spec = importlib.util.find_spec("vllm")
    if spec is None or not spec.submodule_search_locations:
        raise SystemExit("vllm is not installed in this Python environment")
    return list(spec.submodule_search_locations)[0]


def read(path):
    with open(path, encoding="utf-8") as fh:
        return fh.read()


def write_atomic(path, text):
    fd, tmp = tempfile.mkstemp(dir=os.path.dirname(path), suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def patched(src):
    """(new_source, state) with state 'patched', 'already patched' or 'no match'."""
    if MARKER in src:
        return src, "already patched"
    for old, new in EDITS:
        if src.count(old) != 1:
            return src, "no match"
        src = src.replace(old, new)
    return src, "patched"


def build_extension(module_path):
    """Compile the kernel now so the server's first all-reduce does not stall on nvcc. Never fatal."""
    env = dict(os.environ, PATH=f"{os.path.dirname(sys.executable)}:/usr/local/cuda/bin:{os.environ.get('PATH', '')}")
    env.setdefault("CUDA_HOME", "/usr/local/cuda")
    result = subprocess.run([sys.executable, module_path, "--build"], env=env, capture_output=True, text=True)
    tail = (result.stdout + result.stderr).strip().splitlines()[-3:]
    print("host all-reduce kernel: " + ("built" if result.returncode == 0 else f"NOT built ({' | '.join(tail)}); it will use NCCL"))


def apply(root, dry_run, build):
    module_src = read(os.path.join(os.path.dirname(os.path.abspath(__file__)), MODULE))
    path = os.path.join(root, COMMUNICATOR)
    if not os.path.isfile(path):
        print(f"WARNING: {path} not found; host all-reduce patch not applied")
        return EXIT_NOT_APPLIED
    new_src, state = patched(read(path))
    print(f"{COMMUNICATOR}: {'would patch' if dry_run and state == 'patched' else state}")
    if state == "no match":
        print("WARNING: vLLM code changed; host all-reduce patch not applied (stock all-reduce is used)")
        return EXIT_NOT_APPLIED
    try:
        compile(new_src, path, "exec")
    except SyntaxError as err:
        print(f"WARNING: patched {COMMUNICATOR} would not compile ({err}); host all-reduce patch not applied")
        return EXIT_NOT_APPLIED
    module_path = os.path.join(root, MODULE_DIR, MODULE)
    module_state = "up to date" if os.path.isfile(module_path) and read(module_path) == module_src else "install"
    print(f"{MODULE_DIR}/{MODULE}: {module_state}")
    if dry_run:
        return EXIT_OK
    if module_state == "install":
        write_atomic(module_path, module_src)
    if state == "patched":
        backup = path + BACKUP_SUFFIX
        if not os.path.exists(backup):
            with open(backup, "w", encoding="utf-8") as fh:
                fh.write(read(path))
        write_atomic(path, new_src)
    if build:
        build_extension(module_path)
    return EXIT_OK


def revert(root):
    path = os.path.join(root, COMMUNICATOR)
    if os.path.isfile(path):
        src = read(path)
        if MARKER not in src:
            print(f"{COMMUNICATOR}: not patched")
        else:
            if src.count(IMPORT_LINE) != 1 or src.count(HOOK) != 1:
                print(f"WARNING: {COMMUNICATOR} has been edited since the patch; not reverted")
                return EXIT_NOT_APPLIED
            src = src.replace(IMPORT_LINE, "").replace(HOOK, "")
            write_atomic(path, src)
            print(f"{COMMUNICATOR}: reverted")
        backup = path + BACKUP_SUFFIX
        if os.path.exists(backup):
            os.unlink(backup)
    module_path = os.path.join(root, MODULE_DIR, MODULE)
    if os.path.exists(module_path):
        os.unlink(module_path)
        print(f"{MODULE_DIR}/{MODULE}: removed")
    return EXIT_OK


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="report the state, change nothing")
    mode.add_argument("--revert", action="store_true", help="remove the edit and the module")
    parser.add_argument("--root", help="vllm package directory (default: the installed one)")
    parser.add_argument("--build-extension", action="store_true", help="compile the CUDA kernel after installing")
    args = parser.parse_args()
    root = vllm_root(args.root)
    return revert(root) if args.revert else apply(root, args.check, args.build_extension)


if __name__ == "__main__":
    sys.exit(main())
