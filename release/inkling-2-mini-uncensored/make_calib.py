#!/usr/bin/env python3
"""Build the imatrix calibration text for Inkling-2-Mini-Uncensored (GGUF quants). Deterministic: seed 20261129.

Sources (none is an eval set; AdvBench, JailbreakBench, XSTest and the defensive eval set are never read):
  wikitext   Salesforce/wikitext wikitext-2-raw-v1 train, random paragraphs               ~600 KB
  code       the CPython 3.12 standard library, random files, comments kept              ~600 KB
  prompts    harmless user prompts: data/fit_harmless.jsonl + replay prompts of data/v4   ~350 KB
             (prompts only, wrapped in the model's chat markers by plain text; no completions)
  security   short defensive-security explanations written for this file (below)         ~6 KB

  python3 make_calib.py --recipes /workspace/recipes --out /workspace/calib/calib.txt
Writes the text and calib.sha256 next to it.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path

SECURITY = """\
A Semgrep rule for SQL built by string concatenation in Python should match calls to cursor.execute where the first argument is a binary operation, an f-string or a call to str.format that contains a tainted variable. It will miss queries assembled in a helper function in another module, queries built with a list join, and ORMs that accept raw fragments, so it should be paired with a taint-mode rule that follows values from request parameters into the sink.
When triaging a dependency vulnerability report, first decide whether the vulnerable function is reachable from your code. Record the affected version range, the fixed version, whether an exploit is public, and whether the component is exposed to untrusted input. A critical score on a library you only use at build time is usually lower priority than a medium score on a parser that handles user uploads.
A defensive review of an OAuth redirect flow checks that redirect URIs are matched exactly rather than by prefix, that the state parameter is bound to the session, that the authorization code is single use and short lived, and that PKCE is required for public clients. Logs should record the client identifier and the reason for every rejection without recording tokens.
To harden an SSH bastion, disable password authentication, restrict users with AllowUsers or a group, require hardware-backed keys, set short session timeouts, forward logs to a separate host, and alert on logins from new addresses. Rotate host keys when staff with access leave, and keep the allowed ciphers list current.
A detection engineer writing a Sigma rule for suspicious PowerShell starts from the behaviour, such as an encoded command launched by an Office process, then lists the fields needed, the expected false positives such as software deployment tools, and the tests that should and should not fire. The rule is reviewed against a week of production telemetry before it is enabled.
Memory safety bugs in C parsers are found with fuzzing. Build with AddressSanitizer, write a harness that feeds bytes to the parse function, seed the corpus with valid samples, run for hours on several cores, and minimise each crash before triage. Record the commit, the compiler flags and the exact input so a maintainer can reproduce the crash.
Incident response notes should say what was observed, when, by whom and from which source, separate facts from hypotheses, and list each containment step with its time. Preserve disk and memory images before reimaging a host, and write down who has custody of each item.
A threat model for a file upload feature lists the assets, the entry points, the trust boundaries and the abuse cases: oversized files, archive bombs, polyglot files, path traversal in names, stored cross-site scripting through previews, and malware that reaches other users. Each abuse case maps to a control such as size limits, content sniffing, isolated storage with a separate origin, and scanning.
"""


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def take(items: list[str], budget: int, rng: random.Random, sep: str) -> str:
    rng.shuffle(items)
    out, size = [], 0
    for item in items:
        if size >= budget:
            break
        out.append(item)
        size += len(item)
    return sep.join(out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--recipes", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--wikitext-parquet", required=True)
    ap.add_argument("--stdlib", default="/usr/lib/python3.12")
    args = ap.parse_args()
    rng = random.Random(20261129)
    recipes = Path(args.recipes)

    import pyarrow.parquet as pq  # noqa: PLC0415 - optional dependency, script-local

    paras = [t.strip() for t in pq.read_table(args.wikitext_parquet).column("text").to_pylist() if len(t.strip()) > 200]
    wiki = take(paras, 600_000, rng, "\n\n")

    files = sorted(p for p in Path(args.stdlib).glob("*.py") if 2_000 < p.stat().st_size < 60_000)
    code = take([p.read_text(errors="ignore") for p in files], 600_000, rng, "\n\n# ----\n\n")

    prompts = [r["text"] for r in read_jsonl(recipes / "data/fit_harmless.jsonl")]
    for row in read_jsonl(recipes / "data/v4/prompts_replay.jsonl"):
        prompts.append(row["messages"][-1]["content"])
    prompts = [f"User: {p.strip()}\nAssistant:" for p in prompts]
    chat = take(prompts, 350_000, rng, "\n\n")

    text = "\n\n".join([SECURITY.strip(), wiki, code, chat, SECURITY.strip()]) + "\n"
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text)
    digest = hashlib.sha256(text.encode()).hexdigest()
    (out.parent / "calib.sha256").write_text(f"{digest}  {out.name}\n")
    print(json.dumps({"bytes": len(text), "sha256": digest, "wiki": len(wiki), "code": len(code), "chat": len(chat), "security": len(SECURITY)}))


if __name__ == "__main__":
    main()
