"""Build the single adapter that scripts/merge_raw.py patches into the raw shard.

  refusal edit : for each edited layer, raw `model.llm.layers.N.attn.wo_ud.weight` gets W + B @ A with
                 B = -s Q, A = Q^T W (scale 1.0), i.e. W' = W - s Q (Q^T W)
  identity LoRA: the saved adapter's tensors (wq_du / wk_dv / wv_dv / gate_attn) with their scale folded into B
                 (scale 2.0 is a power of two, so folding it is exact in float32)

The two sets touch disjoint tensors; this is asserted. The result is a normal adapter file (metadata scale = 1.0),
so merge_raw.py, merge_stream.py and verify_merge.py need no changes.
"""

from __future__ import annotations

import argparse
import json
import hashlib
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from . import core

SHARD = "model-00001-of-00001.safetensors"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while block := f.read(1 << 24):
            h.update(block)
    return h.hexdigest()


def load_identity(path: Path) -> dict[str, torch.Tensor]:
    out: dict[str, torch.Tensor] = {}
    with safe_open(str(path), framework="pt") as h:
        scale = float((h.metadata() or {})["scale"])
        for key in h.keys():
            t = h.get_tensor(key).float()
            if key.endswith("::B"):
                t = (t * scale).contiguous()
            out[key] = t
    return out


def build_adapter(
    shard: Path, q: torch.Tensor, schedule: dict[int, float], out: Path, identity: Path | None = None, meta: dict | None = None
) -> dict:
    names = {core.raw_oproj_name(layer): s for layer, s in schedule.items() if s > 0}
    with safe_open(str(shard), framework="pt") as h:
        raw = {n: h.get_tensor(n) for n in names}
        for n, t in raw.items():
            if t.dtype != torch.bfloat16:
                raise SystemExit(f"{n} is {t.dtype}, expected bfloat16")
            if t.shape[0] != q.shape[0]:
                raise SystemExit(f"{n} out dim {t.shape[0]} != subspace dim {q.shape[0]}")
    tensors = core.edit_adapter_tensors(raw, q, names)
    if identity is not None:
        ident = load_identity(identity)
        clash = {k.rsplit("::", 1)[0] for k in ident} & set(names)
        if clash:
            raise SystemExit(f"identity adapter and refusal edit both touch {sorted(clash)[:3]}")
        tensors.update(ident)
    metadata = {"scale": "1.0", "kind": "refusal_edit+identity" if identity else "refusal_edit"}
    metadata.update({k: str(v) for k, v in (meta or {}).items()})
    save_file(tensors, str(out), metadata=metadata)
    return {
        "adapter": out.name,
        "adapter_sha256": sha256(out),
        "edited_wo_ud_tensors": len(names),
        "identity_tensors": len({k.rsplit('::', 1)[0] for k in tensors}) - len(names),
        "schedule": {str(k): v for k, v in sorted(schedule.items())},
        "rank": int(q.shape[1]),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard", required=True, type=Path)
    ap.add_argument("--direction", required=True, type=Path, help="torch file with {'q': [H,k], 'schedule': {layer: s}}")
    ap.add_argument("--identity", type=Path)
    ap.add_argument("--out", required=True, type=Path)
    a = ap.parse_args()
    d = torch.load(a.direction, map_location="cpu")
    report = build_adapter(a.shard, d["q"], {int(k): float(v) for k, v in d["schedule"].items()}, a.out, a.identity, d.get("meta"))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
