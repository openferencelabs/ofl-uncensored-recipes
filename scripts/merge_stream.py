#!/usr/bin/env python3
"""Rebuild the merged shard as a stream: base shard in, patched shard out, no second copy of the 19.5 GB in memory.

The merge only changes a few hundred MB of BF16 attention tensors, so the merged shard can be rebuilt on any machine from the
base shard plus the small adapter, using the exact same `build_patch` as merge_raw.py. The sha256 of the streamed output is
compared with the sha256 of the shard that was evaluated.

  python3 merge_stream.py --adapter final_adapter.safetensors \\
      --src-file base/model-00001-of-00001.safetensors --dst-file merged/model-00001-of-00001.safetensors \\
      --report merge_stream_report.json [--expect-sha256 <hex>]

  --dry-run   hash only, write nothing
"""

from __future__ import annotations

import argparse
import hashlib
import json
import struct
from collections.abc import Iterator
from pathlib import Path
from typing import BinaryIO

import torch

from merge_raw import CHUNK, build_patch, check_patches, load_adapter


class Source:
    """Base shard bytes: ranged reads for the edited tensors, one sequential pass for the rest."""

    def __init__(self, path: Path | None) -> None:
        if path is None:
            raise SystemExit("--src-file is required")
        self.path = path

    def read(self, offset: int, count: int) -> bytes:
        with self.path.open("rb") as handle:
            handle.seek(offset)
            data = handle.read(count)
        if len(data) != count:
            raise SystemExit(f"short ranged read at {offset}: {len(data)} of {count}")
        return data

    def stream(self) -> Iterator[bytes]:
        with self.path.open("rb") as handle:
            while block := handle.read(CHUNK):
                yield block


class Sink:
    def __init__(self, path: Path | None) -> None:
        if path is None:
            raise SystemExit("--dst-file is required (or pass --dry-run)")
        self.handle: BinaryIO = path.open("wb")

    def write(self, data: bytes) -> None:
        self.handle.write(data)

    def close(self) -> None:
        self.handle.close()


def apply_patches(chunks: Iterator[bytes], patches: list[tuple[int, int, bytes]]) -> Iterator[bytes]:
    """Overlay sorted, non-overlapping (start, end, payload) patches onto a chunked byte stream."""
    position = 0
    index = 0
    for block in chunks:
        block_end = position + len(block)
        scan = index
        buf: bytearray | None = None
        while scan < len(patches) and patches[scan][0] < block_end:
            start, end, payload = patches[scan]
            lo, hi = max(start, position), min(end, block_end)
            if lo < hi:
                if buf is None:
                    buf = bytearray(block)
                buf[lo - position : hi - position] = payload[lo - start : hi - start]
            if end <= block_end:
                index = scan + 1
            scan += 1
        yield bytes(buf) if buf is not None else block
        position = block_end
    if index != len(patches):
        raise SystemExit("some patches fell outside the stream")


def merge_stream(adapter_path: Path, src: Source, dst: Sink | None, expect_sha256: str | None) -> dict:
    head = src.read(0, 8)
    (length,) = struct.unpack("<Q", head)
    header = json.loads(src.read(8, length))
    data_start = 8 + length
    adapter, scale, metadata = load_adapter(adapter_path)

    patches: list[tuple[int, int, bytes]] = []
    report: dict = {"scale": scale, "tensors": {}, "adapter_metadata": metadata}
    for name, (a_mat, b_mat) in sorted(adapter.items()):
        if name not in header:
            raise SystemExit(f"adapter tensor not in checkpoint: {name}")
        entry = header[name]
        start, end = entry["data_offsets"]
        raw = bytearray(src.read(data_start + start, end - start))
        base_w = torch.frombuffer(raw, dtype=torch.bfloat16).reshape(entry["shape"])
        payload, stats = build_patch(name, entry, base_w, a_mat, b_mat, scale)
        patches.append((data_start + start, data_start + end, payload))
        report["tensors"][name] = stats
    patches.sort()
    check_patches(patches)

    digest = hashlib.sha256()
    size = 0
    for block in apply_patches(src.stream(), patches):
        digest.update(block)
        size += len(block)
        if dst is not None:
            dst.write(block)
    if dst is not None:
        dst.close()
    report["sha256"] = digest.hexdigest()
    report["size"] = size
    report["patched_tensors"] = len(patches)
    if expect_sha256 and report["sha256"] != expect_sha256:
        raise SystemExit(f"sha256 mismatch: streamed {report['sha256']} != expected {expect_sha256}")
    report["sha256_matches_expected"] = bool(expect_sha256)
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--adapter", required=True, type=Path)
    parser.add_argument("--src-file", type=Path)
    parser.add_argument("--dst-file", type=Path)
    parser.add_argument("--expect-sha256")
    parser.add_argument("--report", type=Path)
    parser.add_argument("--dry-run", action="store_true", help="hash only, write nothing")
    args = parser.parse_args()
    src = Source(args.src_file)
    dst = None if args.dry_run else Sink(args.dst_file)
    report = merge_stream(args.adapter, src, dst, args.expect_sha256)
    if args.report:
        args.report.write_text(json.dumps(report, indent=2))
    kept = [t["bf16_kept"] for t in report["tensors"].values()]
    print(
        f"streamed {report['size']} bytes sha256={report['sha256']} patched={report['patched_tensors']} "
        f"bf16_kept min {min(kept):.3f} mean {sum(kept) / len(kept):.3f}"
    )


if __name__ == "__main__":
    main()
