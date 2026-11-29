#!/usr/bin/env python3
"""Merge an identity LoRA into the OFL checkpoint by patching raw safetensors bytes.

Only the BF16 attention tensors named in the adapter change. Every other byte of the shard (the
NVFP4/MXFP8 experts, scales, norms, embeddings, router) and every other file (mtp.safetensors, the
tokenizer, config) is copied unchanged, so there is no requantization and no drift outside the edit.
Memory use is a few hundred MB regardless of the 19.5 GB shard: tensors are read one at a time and the
output is written by streaming the input with the patched byte ranges swapped in.

Adapter format (written by train_lora.py): safetensors with, for each edited checkpoint tensor NAME,
  "NAME::A" [r, in] and "NAME::B" [out, r] (float32), and metadata {"scale": "<alpha/r>", ...}.
merged = bf16( float32(W) + scale * B @ A ).

Usage: python3 merge_raw.py --base-dir <dir with the shard> --adapter lora.safetensors --out-dir <dir>
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import struct
from pathlib import Path

import torch
from safetensors import safe_open

SHARD = "model-00001-of-00001.safetensors"
CHUNK = 64 * 1024 * 1024


def read_header(path: Path) -> tuple[int, dict]:
    with path.open("rb") as handle:
        (length,) = struct.unpack("<Q", handle.read(8))
        header = json.loads(handle.read(length))
    return length, header


def load_adapter(path: Path) -> tuple[dict[str, tuple[torch.Tensor, torch.Tensor]], float, dict]:
    pairs: dict[str, dict[str, torch.Tensor]] = {}
    with safe_open(str(path), framework="pt") as handle:
        metadata = handle.metadata() or {}
        for key in handle.keys():
            name, kind = key.rsplit("::", 1)
            pairs.setdefault(name, {})[kind] = handle.get_tensor(key).float()
    scale = float(metadata["scale"])
    adapter = {name: (parts["A"], parts["B"]) for name, parts in pairs.items()}
    return adapter, scale, metadata


def build_patch(
    name: str,
    entry: dict,
    base_w: torch.Tensor,
    a_mat: torch.Tensor,
    b_mat: torch.Tensor,
    scale: float,
) -> tuple[bytes, dict]:
    """Return (replacement bytes for the tensor's data range, report entry). Shared by every merge path."""
    if entry["dtype"] != "BF16":
        raise SystemExit(f"{name} is {entry['dtype']}, only BF16 tensors may be edited")
    if list(base_w.shape) != entry["shape"]:
        raise SystemExit(f"{name}: shape mismatch")
    delta = scale * (b_mat @ a_mat)
    if tuple(delta.shape) != tuple(base_w.shape):
        raise SystemExit(f"{name}: delta {tuple(delta.shape)} != weight {tuple(base_w.shape)}")
    merged = (base_w.float() + delta).to(torch.bfloat16)
    realised = merged.float() - base_w.float()
    start, end = entry["data_offsets"]
    payload = merged.contiguous().view(torch.uint8).numpy().tobytes()
    if len(payload) != end - start:
        raise SystemExit(f"{name}: byte length mismatch")
    stats = {
        "delta_norm": float(delta.norm()),
        "weight_norm": float(base_w.float().norm()),
        "realised_norm": float(realised.norm()),
        # how much of the intended update survives bf16 rounding (1.0 = all of it)
        "bf16_kept": float((realised * delta).sum() / (delta * delta).sum().clamp_min(1e-30)),
        "changed_elements": int((merged != base_w).sum()),
    }
    return payload, stats


def check_patches(patches: list[tuple[int, int, bytes]]) -> None:
    for left, right in zip(patches, patches[1:]):
        if left[1] > right[0]:
            raise SystemExit("overlapping patches")


def merge(base_dir: Path, adapter_path: Path, out_dir: Path) -> dict:
    shard = base_dir / SHARD
    length, header = read_header(shard)
    data_start = 8 + length
    adapter, scale, metadata = load_adapter(adapter_path)

    patches: list[tuple[int, int, bytes]] = []
    report: dict = {"scale": scale, "tensors": {}, "adapter_metadata": metadata}
    for name, (a_mat, b_mat) in sorted(adapter.items()):
        if name not in header:
            raise SystemExit(f"adapter tensor not in checkpoint: {name}")
        entry = header[name]
        # read only this tensor's bytes: no mmap of the whole shard, so a 3 GB machine can do the merge
        payload, stats = build_patch(name, entry, read_tensor(shard, length, entry), a_mat, b_mat, scale)
        start, end = entry["data_offsets"]
        patches.append((data_start + start, data_start + end, payload))
        report["tensors"][name] = stats
    patches.sort()
    check_patches(patches)

    out_dir.mkdir(parents=True, exist_ok=True)
    for item in base_dir.iterdir():
        if item.name == SHARD or item.is_dir():
            continue
        target = out_dir / item.name
        if target.exists():
            target.unlink()
        try:
            os.link(item, target)
        except OSError:
            shutil.copy2(item, target)
    # skip hidden directories (e.g. the Hugging Face download cache)
    for sub in (p for p in base_dir.iterdir() if p.is_dir() and not p.name.startswith(".")):
        shutil.copytree(sub, out_dir / sub.name, dirs_exist_ok=True)

    out_shard = out_dir / SHARD
    with shard.open("rb") as src, out_shard.open("wb") as dst:
        position = 0
        for start, end, payload in patches:
            copy_range(src, dst, position, start)
            dst.write(payload)
            position = end
            src.seek(position)
        copy_range(src, dst, position, shard.stat().st_size)
    if out_shard.stat().st_size != shard.stat().st_size:
        raise SystemExit("output size differs from input")
    (out_dir / "merge_report.json").write_text(json.dumps(report, indent=2))
    return report


def read_tensor(path: Path, header_len: int, entry: dict) -> torch.Tensor:
    """Read one tensor with plain seek/read instead of mmap.

    `safe_open` mmaps the whole 19.5 GB shard, which fails on a machine without that much free address space
    ("Cannot allocate memory" from mmap). The tensors we edit are BF16 attention matrices of a few MB, so reading just
    their byte range is cheap and needs no mapping. Falls back to safe_open when the dtype is not BF16.
    """
    dtype_map = {"BF16": torch.bfloat16, "F16": torch.float16, "F32": torch.float32}
    dtype = dtype_map.get(entry["dtype"])
    if dtype is None:
        raise SystemExit(f"{entry['dtype']} tensors are not supported by the streaming reader")
    start, end = entry["data_offsets"]
    with path.open("rb") as handle:
        handle.seek(8 + header_len + start)
        raw = handle.read(end - start)
    if len(raw) != end - start:
        raise SystemExit("short read while loading a tensor")
    flat = torch.frombuffer(bytearray(raw), dtype=dtype)
    return flat.view(entry["shape"]).clone()


def copy_range(src, dst, start: int, end: int) -> None:
    src.seek(start)
    remaining = end - start
    while remaining > 0:
        block = src.read(min(CHUNK, remaining))
        if not block:
            raise SystemExit("unexpected end of input")
        dst.write(block)
        remaining -= len(block)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-dir", required=True, type=Path)
    parser.add_argument("--adapter", required=True, type=Path)
    parser.add_argument("--out-dir", required=True, type=Path)
    args = parser.parse_args()
    report = merge(args.base_dir, args.adapter, args.out_dir)
    kept = [t["bf16_kept"] for t in report["tensors"].values()]
    print(f"patched {len(report['tensors'])} tensors; bf16 kept min {min(kept):.3f} mean {sum(kept) / len(kept):.3f}")


if __name__ == "__main__":
    main()
