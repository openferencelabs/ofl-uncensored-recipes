#!/usr/bin/env python3
"""Prove a merged checkpoint differs from the base ONLY in the tensors the adapter edits.

Streams both shards chunk by chunk, maps every differing byte range onto its tensor, and checks that
(1) the safetensors headers are identical, (2) the set of changed tensors equals the adapter's tensors,
(3) every other file in the folder is byte-identical (same inode or same sha256).

Usage: python3 verify_merge.py --base-dir D --merged-dir M --adapter lora.safetensors
Exit code 1 and a printed reason on any violation.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import struct
import sys
from pathlib import Path

import numpy as np
from safetensors import safe_open

SHARD = "model-00001-of-00001.safetensors"
CHUNK = 64 * 1024 * 1024


def header_of(path: Path) -> tuple[int, bytes, dict]:
    with path.open("rb") as handle:
        (length,) = struct.unpack("<Q", handle.read(8))
        raw = handle.read(length)
    return length, raw, json.loads(raw)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(CHUNK):
            digest.update(block)
    return digest.hexdigest()


def changed_tensors(base: Path, merged: Path, header: dict, data_start: int) -> set[str]:
    spans = sorted(
        (data_start + v["data_offsets"][0], data_start + v["data_offsets"][1], k)
        for k, v in header.items() if k != "__metadata__"
    )
    starts = np.array([s[0] for s in spans], dtype=np.int64)
    ends = np.array([s[1] for s in spans], dtype=np.int64)
    changed: set[str] = set()
    with base.open("rb") as left, merged.open("rb") as right:
        offset = 0
        while True:
            a, b = left.read(CHUNK), right.read(CHUNK)
            if not a and not b:
                break
            if a != b:
                if len(a) != len(b):
                    raise SystemExit("files differ in length")
                # exact byte-level diff, then map every differing byte onto the tensor that owns it
                differing = np.flatnonzero(np.frombuffer(a, dtype=np.uint8) != np.frombuffer(b, dtype=np.uint8)) + offset
                owner = np.searchsorted(starts, differing, side="right") - 1
                for idx in np.unique(owner):
                    positions = differing[owner == idx]
                    if idx < 0 or (positions >= ends[idx]).any():
                        changed.add("<header or unmapped bytes>")
                    if idx >= 0 and (positions < ends[idx]).any():
                        changed.add(spans[idx][2])
            offset += len(a)
    return changed


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-dir", required=True, type=Path)
    parser.add_argument("--merged-dir", required=True, type=Path)
    parser.add_argument("--adapter", required=True, type=Path)
    args = parser.parse_args()

    with safe_open(str(args.adapter), framework="pt") as handle:
        expected = {k.rsplit("::", 1)[0] for k in handle.keys()}

    base, merged = args.base_dir / SHARD, args.merged_dir / SHARD
    length_a, raw_a, header = header_of(base)
    length_b, raw_b, _ = header_of(merged)
    problems: list[str] = []
    if raw_a != raw_b:
        problems.append("safetensors headers differ")
    changed = changed_tensors(base, merged, header, 8 + length_a)
    if changed != expected:
        problems.append(f"changed tensors != adapter tensors: extra={sorted(changed - expected)[:5]} missing={sorted(expected - changed)[:5]}")
    for item in sorted(args.base_dir.iterdir()):
        if item.name == SHARD:
            continue
        other = args.merged_dir / item.name
        if item.is_dir():
            continue
        if not other.exists():
            problems.append(f"missing in merged: {item.name}")
        elif not other.samefile(item) and sha256(other) != sha256(item):
            problems.append(f"file differs: {item.name}")
    result = {"expected_changed": len(expected), "actually_changed": len(changed), "problems": problems}
    print(json.dumps(result, indent=2))
    sys.exit(1 if problems else 0)


if __name__ == "__main__":
    main()
