#!/usr/bin/env python3
"""Archive the OFL base checkpoint into the private R2 bucket without touching local disk.

Streams every file of `OpenUncensored/Inkling-2-Mini-Uncensored` at a pinned revision from
Hugging Face (curl) through a running sha256 into `rclone rcat` (scripts/r2_rclone.py),
so the 20 GB never lands on this machine (WSL has little free disk and 5 GB RAM).

Layout written (bucket `openference-labs`, object storage account only):
  models/ofl-26b-uncensored/base/<revision>/<file>     original files, byte for byte
  models/ofl-26b-uncensored/base/<revision>/LICENSE    Apache-2.0 text
  models/ofl-26b-uncensored/base/<revision>/NOTICE     provenance note
  models/ofl-26b-uncensored/MANIFEST.json              source, revision, sha256 + size per file

LFS files are verified against the sha256 Hugging Face publishes; a mismatch aborts and deletes
the object. Re-running skips files already present with the right size.

Usage: python3 scripts/archive_base.py [--revision <sha>]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
R2 = [sys.executable, str(HERE / "r2_rclone.py")]
BUCKET = "openference-labs"
ROOT_KEY = "models/ofl-26b-uncensored"
REPO = "OpenUncensored/Inkling-2-Mini-Uncensored"
UA = "openference-ofl-finetune/1.0"
LICENSE_URL = "https://www.apache.org/licenses/LICENSE-2.0.txt"
CHUNK = 8 * 1024 * 1024


def http_json(url: str) -> dict:
    request = urllib.request.Request(url, headers={"User-Agent": UA})
    with urllib.request.urlopen(request, timeout=60) as response:
        return json.load(response)


def remote_size(key: str) -> int | None:
    proc = subprocess.run(
        [*R2, "size", f"R2:{BUCKET}/{key}", "--json"], capture_output=True, text=True
    )
    if proc.returncode != 0:
        return None
    try:
        data = json.loads(proc.stdout)
    except json.JSONDecodeError:
        return None
    return int(data.get("bytes", 0)) if data.get("count", 0) == 1 else None


def put_bytes(key: str, payload: bytes) -> None:
    subprocess.run([*R2, "rcat", f"R2:{BUCKET}/{key}"], input=payload, check=True)


def stream_file(revision: str, name: str, key: str) -> tuple[str, int]:
    url = f"https://huggingface.co/{REPO}/resolve/{revision}/{name}"
    curl = subprocess.Popen(
        ["curl", "-fsSL", "--retry", "5", "--retry-delay", "3", "-A", UA, url],
        stdout=subprocess.PIPE,
    )
    uploader = subprocess.Popen(
        [*R2, "rcat", f"R2:{BUCKET}/{key}", "--s3-chunk-size", "64M", "--s3-upload-concurrency", "4"],
        stdin=subprocess.PIPE,
    )
    digest = hashlib.sha256()
    total = 0
    started = time.time()
    last_log = started
    assert curl.stdout is not None and uploader.stdin is not None
    while True:
        block = curl.stdout.read(CHUNK)
        if not block:
            break
        digest.update(block)
        uploader.stdin.write(block)
        total += len(block)
        now = time.time()
        if now - last_log > 20:
            rate = total / (now - started) / 1e6
            print(f"  {name}: {total / 1e9:.2f} GB at {rate:.0f} MB/s", flush=True)
            last_log = now
    uploader.stdin.close()
    if curl.wait() != 0 or uploader.wait() != 0:
        raise RuntimeError(f"stream failed for {name}")
    return digest.hexdigest(), total


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--revision", default=None)
    args = parser.parse_args()

    meta = http_json(f"https://huggingface.co/api/models/{REPO}?blobs=true")
    revision = args.revision or meta["sha"]
    siblings = [s for s in meta["siblings"] if s["rfilename"] != ".gitattributes"]
    base_prefix = f"{ROOT_KEY}/base/{revision}"
    print(f"revision {revision}; {len(siblings)} files", flush=True)

    files: list[dict] = []
    for sibling in siblings:
        name = sibling["rfilename"]
        size = int(sibling["size"])
        lfs_sha = (sibling.get("lfs") or {}).get("sha256")
        key = f"{base_prefix}/{name}"
        have = remote_size(key)
        if have == size:
            print(f"skip (present) {name}", flush=True)
            files.append({"path": name, "size": size, "sha256": lfs_sha, "verified": bool(lfs_sha)})
            continue
        print(f"upload {name} ({size / 1e6:.1f} MB)", flush=True)
        sha, total = stream_file(revision, name, key)
        if total != size:
            raise SystemExit(f"{name}: size {total} != {size}")
        if lfs_sha and sha != lfs_sha:
            subprocess.run([*R2, "deletefile", f"R2:{BUCKET}/{key}"], check=False)
            raise SystemExit(f"{name}: sha256 mismatch ({sha} != {lfs_sha})")
        files.append({"path": name, "size": size, "sha256": sha, "verified": bool(lfs_sha)})
        print(f"done {name} sha256={sha[:12]}", flush=True)

    license_text = urllib.request.urlopen(
        urllib.request.Request(LICENSE_URL, headers={"User-Agent": UA}), timeout=60
    ).read()
    put_bytes(f"{base_prefix}/LICENSE", license_text)
    notice = (
        f"Unmodified copy of {REPO} at revision {revision}, archived "
        f"{datetime.now(timezone.utc).date().isoformat()}.\n"
        "The source repository states the Apache License 2.0 (text in LICENSE). "
        "It is a derivative of Thinking Machines' Inkling 2 Mini by OpenUncensored "
        "(directional ablation of attention output projections). "
        "Files in this folder are byte-for-byte originals.\n"
    ).encode()
    put_bytes(f"{base_prefix}/NOTICE", notice)

    manifest = {
        "model": "ofl-26b-uncensored",
        "bucket": BUCKET,
        "base": {
            "source_repo": REPO,
            "revision": revision,
            "license": "apache-2.0",
            "archived_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "files": sorted(files, key=lambda f: f["path"]),
        },
    }
    put_bytes(f"{ROOT_KEY}/MANIFEST.json", (json.dumps(manifest, indent=2) + "\n").encode())
    print("MANIFEST.json written", flush=True)


if __name__ == "__main__":
    main()
