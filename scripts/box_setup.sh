#!/bin/bash
# One-shot setup for the RENTED GPU box (single 80 GB+ GPU). Not for any production host.
#
#   tar czf /tmp/recipes.tgz --exclude=.git --exclude=__pycache__ -C <repo parent> ofl-uncensored-recipes   # includes data/raw
#   scp /tmp/recipes.tgz root@<host>:/workspace/ && ssh root@<host> 'mkdir -p /workspace/recipes && tar xzf /workspace/recipes.tgz -C /workspace/recipes --strip-components=1'
#   ssh root@<host> 'nohup bash /workspace/recipes/scripts/box_setup.sh > /workspace/setup.log 2>&1 &'
#
# One environment both runs the HF-transformers editing code (uncensor/) and serves with vLLM for evaluation: the exact
# pinned stack in stack/requirements.lock. The ORIGINAL model is downloaded from Hugging Face at a pinned revision
# (public, Apache-2.0, no token needed). No cloud-storage credentials and no HF token ever exist on this machine.
set -euo pipefail

W=/workspace
HERE="$(cd "$(dirname "$0")/.." && pwd)"
REV=c9d028302cd0f035fdf8e7e91f089a4ce94d2195
REPO=thinkingmachines/Inkling-2-Mini
LOCK="${HERE}/stack/requirements.lock"
stamp() { echo "[$(date +%H:%M:%S)] $*"; }

stamp "gpu"; nvidia-smi --query-gpu=name,memory.total,driver_version,compute_cap --format=csv,noheader
df -h "${W}" | tail -1

if ! command -v uv >/dev/null; then
  # The image is Ubuntu 24.04 with PEP 668 (externally managed): pip refuses a system install, so use the standalone installer.
  curl -LsSf https://astral.sh/uv/install.sh | sh || pip install -q --break-system-packages uv
  export PATH="${HOME}/.local/bin:${PATH}"
fi

stamp "env (pinned vLLM nightly stack)"
if [ ! -x "${W}/vllm-env/bin/python" ]; then
  uv venv "${W}/vllm-env" --python 3.12
  # shellcheck disable=SC1091
  source "${W}/vllm-env/bin/activate"
  # The nightly index prunes old builds; vLLM keeps every commit's wheel on a per-commit index (full 40-char sha).
  VLLM_COMMIT=944ec109da42f696cab16d67a977cf4f26e6d263   # the "+g944ec109d" in the pinned version
  if ! uv pip install -r "${LOCK}" --torch-backend=auto --extra-index-url https://wheels.vllm.ai/nightly \
       && ! uv pip install -r "${LOCK}" --torch-backend=auto --extra-index-url "https://wheels.vllm.ai/${VLLM_COMMIT}"; then
    stamp "PINNED BUILD UNAVAILABLE: latest nightly instead (versions below must be re-checked before trusting any number)"
    uv pip install -U vllm --torch-backend=auto --extra-index-url https://wheels.vllm.ai/nightly
  fi
  # Extras are installed UNDER the lock as constraints. A bare `-U` here once upgraded torch 2.14 -> 2.15 (and triton, numpy, the CUDA
  # libs) under the pinned vLLM build, i.e. a different stack than the one the earlier numbers were measured on.
  uv pip install -q -c "${LOCK}" hf_transfer pandas pyarrow accelerate pillow matplotlib "optuna==5.1.0" "huggingface_hub>=1.0"
fi

stamp "original model @ ${REV}"
# shellcheck disable=SC1091
source "${W}/vllm-env/bin/activate"
export HF_HUB_ENABLE_HF_TRANSFER=1
hf download "${REPO}" --revision "${REV}" --local-dir "${W}/base" >/dev/null
ls -la "${W}/base" | head -30
WANT=65e60f51aa1284d4fb022584908c315270334d991828bb774af60584523539d1   # official LFS sha256 of the shard at ${REV}
GOT="$(cd "${W}/base" && sha256sum model-00001-of-00001.safetensors | cut -d' ' -f1)"
echo "${GOT}  model-00001-of-00001.safetensors" > "${W}/base.shard.sha256"
if [ "${GOT}" != "${WANT}" ]; then echo "ORIGINAL SHARD HASH MISMATCH: got ${GOT}, want ${WANT}"; exit 3; fi
echo "original shard sha256 verified"

stamp "versions"
python - <<'PY'
import torch, transformers, vllm, optuna
print("torch", torch.__version__, "cuda", torch.version.cuda, "| transformers", transformers.__version__, "| vllm", vllm.__version__, "| optuna", optuna.__version__)
print("gpu", torch.cuda.get_device_name(0), round(torch.cuda.get_device_properties(0).total_memory / 2**30), "GiB", "sm_%d%d" % torch.cuda.get_device_capability(0))
print("arch list in this torch build:", torch.cuda.get_arch_list())
PY
stamp "SETUP DONE"
