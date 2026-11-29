"""A tiny raw-format shard for rehearsing the GPU-session driver on a CPU (see real_run.py --tiny)."""

from __future__ import annotations

from pathlib import Path

import torch
from safetensors.torch import save_file

from . import core, preflight

SHARD = "model-00001-of-00001.safetensors"


def write_synthetic_shard(model, out_dir: Path, seed: int = 0) -> dict:
    """A raw-format shard from the tiny model: BF16 attention tensors under their raw names plus filler tensors
    of other dtypes (stand-ins for NVFP4 experts, norms, router, embeddings)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    g = torch.Generator().manual_seed(seed)
    tensors: dict[str, torch.Tensor] = {}
    for layer in core.decoder_layers(model):
        for stem in preflight.RAW_TO_HF:
            lin = preflight._hf_module(model, layer, stem)
            tensors[preflight.raw_name(layer, stem)] = lin.weight.detach().to(torch.bfloat16).contiguous().clone()
        tensors[f"model.llm.layers.{layer}.mlp.experts.fake.weight"] = torch.randint(0, 255, (32, 48), dtype=torch.uint8, generator=g)
        tensors[f"model.llm.layers.{layer}.mlp.router.weight"] = torch.randn(8, 64, generator=g)
        tensors[f"model.llm.layers.{layer}.norm.weight"] = torch.randn(64, generator=g)
    tensors["model.llm.embed.weight"] = torch.randn(512, 64, generator=g).to(torch.bfloat16)
    save_file(tensors, str(out_dir / SHARD), metadata={"format": "pt"})
    (out_dir / "config.json").write_text('{"model_type": "inkling2_loop"}\n')
    (out_dir / "mtp.safetensors").write_bytes(bytes(range(256)) * 8)
    (out_dir / "tokenizer.json").write_text("{}\n")
    return {"n_tensors": len(tensors)}
