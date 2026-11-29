"""reproduce.json: everything needed to rebuild a model from the pinned base, and a verifier that re-derives
the checkable parts (data hashes, package versions, file hashes) from the files on disk."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata as md
import json
import platform
from pathlib import Path

PACKAGES = ("torch", "transformers", "safetensors", "numpy", "optuna", "pyarrow")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while block := f.read(1 << 24):
            h.update(block)
    return h.hexdigest()


def versions() -> dict[str, str]:
    out = {}
    for p in PACKAGES:
        try:
            out[p] = md.version(p)
        except md.PackageNotFoundError:
            out[p] = "not installed"
    return out


def write(path: Path, *, base: dict, data_dir: Path, seeds: dict, tuned: dict, artifacts: dict[str, Path], results: dict | None = None) -> dict:
    manifest = json.loads((data_dir / "MANIFEST.json").read_text())
    doc = {
        "schema": 1,
        "base": base,  # {"repo": ..., "revision": ..., "shard_sha256": ..., "shard_bytes": ...}
        "data": {"manifest_sha256": sha256(data_dir / "MANIFEST.json"), "files": {k: v["sha256"] for k, v in manifest["files"].items()}},
        "seeds": seeds,
        "tuned": tuned,
        "artifacts": {name: {"file": p.name, "sha256": sha256(p), "bytes": p.stat().st_size} for name, p in artifacts.items()},
        "results": results or {},
        "environment": {"python": platform.python_version(), "packages": versions()},
    }
    path.write_text(json.dumps(doc, indent=2, sort_keys=True) + "\n")
    return doc


def verify(path: Path, data_dir: Path, artifacts_dir: Path | None = None) -> list[str]:
    """Return a list of problems (empty = reproducible as far as the files on disk can tell)."""
    doc = json.loads(path.read_text())
    problems: list[str] = []
    if sha256(data_dir / "MANIFEST.json") != doc["data"]["manifest_sha256"]:
        problems.append("data MANIFEST.json changed since reproduce.json was written")
    for name, digest in doc["data"]["files"].items():
        f = data_dir / name
        if not f.exists() or sha256(f) != digest:
            problems.append(f"data file {name} missing or changed")
    if artifacts_dir is not None:
        for name, info in doc["artifacts"].items():
            f = artifacts_dir / info["file"]
            if not f.exists() or sha256(f) != info["sha256"]:
                problems.append(f"artifact {name} ({info['file']}) missing or changed")
    here = versions()
    for p, v in doc["environment"]["packages"].items():
        if v != "not installed" and here.get(p) != v:
            problems.append(f"package {p}: recorded {v}, installed {here.get(p)}")
    return problems


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("reproduce_json", type=Path)
    ap.add_argument("--data", type=Path, default=Path("data"))
    ap.add_argument("--artifacts", type=Path)
    a = ap.parse_args()
    probs = verify(a.reproduce_json, a.data, a.artifacts)
    print("\n".join(probs) if probs else "OK")
    raise SystemExit(1 if probs else 0)
