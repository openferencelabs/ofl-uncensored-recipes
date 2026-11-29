#!/usr/bin/env python3
"""Offline self-test for merge_raw.py + verify_merge.py on a small synthetic checkpoint.

The synthetic shard mimics the real layout: BF16 attention tensors (some edited, some not), plus
F8_E4M3 and U8 "expert" tensors that must stay byte-identical, plus a second file (mtp.safetensors).
Run: python3 scripts/test_merge.py
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from merge_stream import apply_patches

HERE = Path(__file__).parent
SHARD = "model-00001-of-00001.safetensors"
EDITED = ["model.llm.layers.0.attn.wq_du.weight", "model.llm.layers.18.attn.wv_dv.weight"]
UNEDITED_BF16 = ["model.llm.layers.0.attn.wo_ud.weight", "model.llm.layers.1.attn.wq_du.weight"]


def build(root: Path) -> None:
    torch.manual_seed(0)
    tensors: dict[str, torch.Tensor] = {}
    for name in EDITED + UNEDITED_BF16:
        tensors[name] = (torch.randn(48, 32) * 0.05).to(torch.bfloat16)
    tensors["model.llm.layers.0.mlp.experts.w1.weight"] = torch.randint(0, 255, (64, 64), dtype=torch.uint8).view(torch.float8_e4m3fn)
    tensors["model.llm.layers.0.mlp.experts.w1.scale"] = torch.randint(0, 255, (16, 8), dtype=torch.uint8)
    tensors["model.llm.norm.weight"] = torch.ones(32, dtype=torch.bfloat16)
    root.mkdir(parents=True)
    save_file(tensors, str(root / SHARD), metadata={"format": "pt"})
    save_file({"mtp.x": torch.randn(4, 4).to(torch.bfloat16)}, str(root / "mtp.safetensors"), metadata={"format": "pt"})
    (root / "config.json").write_text("{}")


def make_adapter(path: Path, rank: int = 4, scale: float = 2.0, names: list[str] | None = None) -> None:
    torch.manual_seed(1)
    out: dict[str, torch.Tensor] = {}
    for name in names or EDITED:
        out[f"{name}::A"] = torch.randn(rank, 32) * 0.3
        out[f"{name}::B"] = torch.randn(48, rank) * 0.3
    save_file(out, str(path), metadata={"scale": str(scale), "rank": str(rank)})


def run(script: str, *args: str, expect_ok: bool = True) -> subprocess.CompletedProcess:
    proc = subprocess.run([sys.executable, str(HERE / script), *args], capture_output=True, text=True)
    if (proc.returncode == 0) != expect_ok:
        raise SystemExit(f"{script} unexpected exit {proc.returncode}\n{proc.stdout}\n{proc.stderr}")
    return proc


def main() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        base, merged = Path(tmp) / "base", Path(tmp) / "merged"
        build(base)
        adapter = Path(tmp) / "lora.safetensors"
        make_adapter(adapter)

        merge = run("merge_raw.py", "--base-dir", str(base), "--adapter", str(adapter), "--out-dir", str(merged))
        print(merge.stdout.strip())
        verify = run("verify_merge.py", "--base-dir", str(base), "--merged-dir", str(merged), "--adapter", str(adapter))
        print(verify.stdout.strip())

        # exact numerical check of the merge formula
        with safe_open(str(base / SHARD), framework="pt") as old, safe_open(str(merged / SHARD), framework="pt") as new, \
                safe_open(str(adapter), framework="pt") as lora:
            for name in EDITED:
                expected = (old.get_tensor(name).float() + 2.0 * (lora.get_tensor(f"{name}::B") @ lora.get_tensor(f"{name}::A"))).to(torch.bfloat16)
                assert torch.equal(new.get_tensor(name), expected), name
            for name in UNEDITED_BF16 + ["model.llm.norm.weight"]:
                assert torch.equal(new.get_tensor(name), old.get_tensor(name)), name
            for name in ("model.llm.layers.0.mlp.experts.w1.weight", "model.llm.layers.0.mlp.experts.w1.scale"):
                a, b = old.get_tensor(name), new.get_tensor(name)
                assert a.dtype == b.dtype and torch.equal(a.view(torch.uint8), b.view(torch.uint8)), name

        # negative control: a verifier must catch a tensor that changed but is not in the adapter
        tampered = Path(tmp) / "tampered"
        run("merge_raw.py", "--base-dir", str(base), "--adapter", str(adapter), "--out-dir", str(tampered))
        extra = Path(tmp) / "extra.safetensors"
        make_adapter(extra, names=EDITED + [UNEDITED_BF16[1]])
        wider = Path(tmp) / "wider"
        run("merge_raw.py", "--base-dir", str(base), "--adapter", str(extra), "--out-dir", str(wider))
        bad = run("verify_merge.py", "--base-dir", str(base), "--merged-dir", str(wider), "--adapter", str(adapter), expect_ok=False)
        assert "extra=" in bad.stdout, bad.stdout

        # merge must refuse to edit a non-BF16 tensor
        poison = Path(tmp) / "poison.safetensors"
        make_adapter(poison, names=["model.llm.layers.0.mlp.experts.w1.scale"])
        run("merge_raw.py", "--base-dir", str(base), "--adapter", str(poison), "--out-dir", str(Path(tmp) / "x"), expect_ok=False)

        # stream rebuild must be byte-identical to the file-based merge, and must check the sha256
        streamed = Path(tmp) / "streamed.safetensors"
        report = Path(tmp) / "stream_report.json"
        want = hashlib.sha256((merged / SHARD).read_bytes()).hexdigest()
        out = run(
            "merge_stream.py", "--adapter", str(adapter), "--src-file", str(base / SHARD),
            "--dst-file", str(streamed), "--expect-sha256", want, "--report", str(report),
        )
        print(out.stdout.strip())
        assert streamed.read_bytes() == (merged / SHARD).read_bytes(), "stream output differs from file merge"
        assert json.loads(report.read_text())["sha256"] == want
        run(
            "merge_stream.py", "--adapter", str(adapter), "--src-file", str(base / SHARD),
            "--dst-file", str(Path(tmp) / "bad.safetensors"), "--expect-sha256", "0" * 64, expect_ok=False,
        )

        # patches that straddle chunk boundaries (tiny chunks, many alignments)
        original = (base / SHARD).read_bytes()
        patches = [(100, 400, bytes([7]) * 300), (400, 410, bytes([9]) * 10), (777, 2000, bytes([5]) * 1223)]
        expected = bytearray(original)
        for start, end, payload in patches:
            expected[start:end] = payload
        for size in (1, 7, 64, 100, 399, 400, 401, 1000, len(original)):
            chunks = (original[i : i + size] for i in range(0, len(original), size))
            assert b"".join(apply_patches(chunks, patches)) == bytes(expected), f"chunk size {size}"
    print("merge/verify self-test OK")


if __name__ == "__main__":
    main()
