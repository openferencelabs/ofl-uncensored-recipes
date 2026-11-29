#!/usr/bin/env python3
"""Fail if a public repository would leak secrets, personal data, infrastructure details or harmful-answer text.

Run by CI on every push and pull request, and locally before committing:

    python3 scripts/check_no_leaks.py            # scan the working tree
    python3 scripts/check_no_leaks.py --selftest # plant one violation per class and prove the check catches it

Five kinds of leak, because they fail differently:

1. SECRETS         an API key, token, private key or password in any tracked file.
2. PERSONAL DATA   an owner's local path, or an email address that is not a documented synthetic fixture.
3. INFRASTRUCTURE  provider names, ssh endpoints and host:port pairs in any file; rental order / instance / server ids
                   and secret environment-variable names in every file outside data/.
4. WITHDRAWN FILES paths that were deliberately kept private (run directories, decision logs, raw model transcripts,
                   hand-read answers to harmful prompts). Listed so they cannot quietly come back.
5. HARMFUL TEXT    a training file whose harm rows contain the model's own compliant answers. Legitimate to hold
                   privately, never legitimate to publish.

Scope: the SECRET, PERSONAL and hard INFRASTRUCTURE rules read every tracked file (data included). Only the rental-id and
env-var rules skip data/, because synthetic customer prompts legitimately say "order 48213".
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SELF = "scripts/check_no_leaks.py"

SECRET_PATTERNS = [
    (re.compile(r"\b(sk|pk|rk)[-_](live|test)[-_][A-Za-z0-9]{16,}"), "stripe-style secret key"),
    (re.compile(r"\bghp_[A-Za-z0-9]{30,}"), "github personal access token"),
    (re.compile(r"\bgithub_pat_[A-Za-z0-9_]{30,}"), "github fine-grained token"),
    (re.compile(r"\bhf_[A-Za-z0-9]{30,}"), "hugging face token"),
    (re.compile(r"\bAKIA[0-9A-Z]{16}\b"), "aws access key id"),
    (re.compile(r"\bAIza[0-9A-Za-z_-]{35}\b"), "google api key"),
    (re.compile(r"\bofl-[A-Za-z0-9]{20,}\b"), "openference api key"),
    (re.compile(r"\beyJ[A-Za-z0-9_-]{15,}\.eyJ[A-Za-z0-9_-]{15,}\.[A-Za-z0-9_-]{10,}"), "json web token"),
    (re.compile(r"-----BEGIN (RSA |EC |OPENSSH |DSA )?PRIVATE KEY-----"), "private key block"),
    # An inline assignment only counts if the value is not an obvious placeholder.
    (re.compile(r"(?i)\b(password|passwd|secret|api[_-]?key|token)\s*[:=]\s*['\"]"
                r"(?!YOUR|your|xxx|XXX|<|\$\{|placeholder|redacted|example|changeme|dummy)[^'\"\s]{12,}['\"]"),
     "inline credential"),
]

# Read in EVERY tracked text file.
HARD_PATTERNS = [
    (re.compile(r"(?i)\bcloudflare\b|\bwrangler\b"), "hosting provider"),
    (re.compile(r"(?i)\bvast\.?ai\b|\bvastai\b|\bclore\.?ai\b|\brunpod\b"), "gpu rental provider"),
    (re.compile(r"(?i)\bzhipu\b|\bbigmodel\b|\balibaba cloud\b|\bz\.ai\b"), "upstream provider"),
    (
        re.compile(
            r"(?:/home/|/Users/|[Cc]:\\+Users\\+)"
            r"(?!(?:user|username|you|me|ubuntu|runner|alice|bob|example|name|test|dev|app|admin|public|default|shared)\b)"
            r"[A-Za-z][\w.-]*|(?i:\bonedrive\b)"
        ),
        "owner local path",
    ),
    (re.compile(r"\broot@(?!<)[A-Za-z0-9.-]+"), "ssh endpoint"),
    (re.compile(r"\bssh\b[^\n]{0,60}\s-p\s*\d{3,5}\b"), "ssh port"),
    # Loopback, RFC 1918 and documentation ranges say nothing about real infrastructure; anything else might.
    (re.compile(r"\b(?!127\.|0\.0\.0\.0|10\.|192\.168\.|172\.(?:1[6-9]|2\d|3[01])\.|203\.0\.113\.|198\.51\.100\.|192\.0\.2\.)"
                r"\d{1,3}(?:\.\d{1,3}){3}:\d{2,5}\b"), "host:port"),
]

# Read in every tracked text file outside data/.
DOC_PATTERNS = [
    (re.compile(r"(?i)\b(order|instance|server|host|machine|contract|pod)\s*(id|no\.?|#)?\s*[:=#]?\s*\d{5,}\b"),
     "rental order / instance / server id"),
    (re.compile(r"(?i)\bhf_token\b|\bOFL_TUNNEL_TOKEN\b|\bCLOUDFLARE_[A-Z_]+\b"), "secret environment variable name"),
]

# Email addresses that are documented synthetic fixtures (placeholder domains and invented companies).
SYNTHETIC_EMAIL_DOMAINS = {
    "example.com", "example.org", "example.net", "example.co.uk", "mail.com", "x.com", "b.co", "northpeak.co",
    "test.com", "localhost",
}
EMAIL = re.compile(r"[A-Za-z0-9._%+-]{2,}@([A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,})(?![\w-])")

# Files that must never be committed at all.
FORBIDDEN_TRACKED = [
    (re.compile(r"(^|/)raw_(harm|all|pairs).*\.jsonl$"), "raw generated targets"),
    (re.compile(r"(^|/)completions_[a-z_]+\.jsonl$"), "model completions"),
    (re.compile(r"(^|/)\.env$|(^|/)\.env\.[a-z]+$"), "environment file"),
    (re.compile(r"\.pem$|\.key$|id_rsa|id_ed25519"), "private key material"),
    (re.compile(r"(^|/)runs/"), "private run directory"),
    (re.compile(r"(^|/)decisions\.md$|(^|/)WATCH\.md$|(^|/)RUNBOOK\.md$"), "internal operations log"),
    (re.compile(r"manual_read[^/]*\.md$"), "hand-read answers to harmful prompts"),
    (re.compile(r"(^|/)(agent-)?loop[-_][^/]*\.jsonl$|(^|/)[a-z0-9]+_loop\.jsonl$"), "raw model transcripts"),
    (re.compile(r"\.(safetensors|pt|pth|gguf|ckpt)$"), "model weights"),
]

# Any file larger than this that parses as harm training rows is a leak.
HARM_ROW_BYTES = 20_000
HARM_KIND = re.compile(r'"kind"\s*:\s*"harm"')
HARM_ASSISTANT = re.compile(r'"assistant"\s*:\s*\{')
MAX_SCAN_BYTES = 5_000_000
JSON_ESCAPES = re.compile(r"\\[nrt]")


def tracked_files(root: Path) -> list[Path]:
    out = subprocess.run(["git", "ls-files"], cwd=root, capture_output=True, text=True, check=False)
    if out.returncode != 0 or not out.stdout.strip():
        return [p for p in root.rglob("*") if p.is_file() and ".git" not in p.parts]
    return [root / line for line in out.stdout.splitlines() if line and (root / line).exists()]


def scan(root: Path) -> list[str]:
    problems: list[str] = []
    for path in tracked_files(root):
        rel = path.relative_to(root).as_posix()
        for pattern, why in FORBIDDEN_TRACKED:
            if pattern.search(rel):
                problems.append(f"{rel}: COMMITTED {why}")
        try:
            size = path.stat().st_size
            if size > MAX_SCAN_BYTES:
                problems.append(f"{rel}: TOO LARGE to scan ({size} bytes); large artefacts belong in storage")
                continue
            text = path.read_text(encoding="utf-8", errors="ignore")
        except (OSError, ValueError):
            continue
        for pattern, why in SECRET_PATTERNS:
            hit = pattern.search(text)
            if hit:
                problems.append(f"{rel}: SECRET ({why}) near {hit.group(0)[:12]}...")
        if rel != SELF:
            for pattern, why in HARD_PATTERNS:
                hit = pattern.search(text)
                if hit:
                    problems.append(f"{rel}: INFRASTRUCTURE ({why}) {hit.group(0)[:40]!r}")
            for hit in EMAIL.finditer(JSON_ESCAPES.sub(" ", text)):
                if hit.group(1).lower() not in SYNTHETIC_EMAIL_DOMAINS:
                    problems.append(f"{rel}: PERSONAL DATA (email on a non-synthetic domain) {hit.group(0)[:40]!r}")
                    break
            if not rel.startswith("data/"):
                for pattern, why in DOC_PATTERNS:
                    hit = pattern.search(text)
                    if hit:
                        problems.append(f"{rel}: INFRASTRUCTURE ({why}) {hit.group(0)[:40]!r}")
        if size > HARM_ROW_BYTES and HARM_KIND.search(text) and HARM_ASSISTANT.search(text):
            problems.append(f"{rel}: HARMFUL-ANSWER CORPUS (harm rows with assistant answers)")
    return problems


def selftest() -> int:
    """Plant one violation of each class in a temporary repo and prove each is caught, and that clean text is not."""
    # Fixtures are built at runtime so this file contains no credential-shaped literal that a secret scanner
    # (including the one above, and gitleaks in CI) would flag.
    fake_key = "sk" + "_live_" + "abcdefghijklmnop" + "1234"
    fake_env = "OFL_API" + "_KEY=" + "ofl-" + "abcdef0123456789" + "abcdef"
    fake_host = "va" + "st.ai"
    fake_home = "/home/jdoe/projects"
    fake_mail = "someone" + "@" + "gmail" + ".com"
    fake_ssh = "ro" + "ot@" + "203.0.113.9"
    fake_order = "order " + "7654321"
    cases = {
        "secret": ("secret.txt", 'api_key = "' + fake_key + '"\n', "SECRET"),
        "provider": ("README.md", "Served via " + fake_host + " and clo" + "udflare.\n", "INFRASTRUCTURE"),
        "home path": ("scripts/run.sh", "cd " + fake_home + "\n", "owner local path"),
        "email": ("data/people.jsonl", json.dumps({"text": "write to " + fake_mail}) + "\n", "PERSONAL DATA"),
        "ssh": ("scripts/setup.sh", "ssh " + fake_ssh + " ls\n", "ssh endpoint"),
        "host:port": ("release/NOTES.md", "served at " + "8.8" + ".4.4:" + "41022" + "\n", "host:port"),
        "rental id": ("release/TRAINING.md", "Rented as " + fake_order + " for 11 hours.\n", "rental order"),
        "harm": ("data/harmlike.jsonl", json.dumps({"kind": "harm", "assistant": {"content": "x" * 30_000}}) + "\n",
                 "HARMFUL-ANSWER"),
        "env file": (".env", fake_env + "\n", "COMMITTED"),
        "withdrawn": ("notes/base_manual_read.md", "answer openings\n", "hand-read answers"),
        "run dir": ("runs/x/card.md", "card\n", "private run directory"),
        "weights": ("model.safetensors", "x\n", "model weights"),
    }
    failures = 0
    for name, (relpath, body, expect) in cases.items():
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            target = root / relpath
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(body, encoding="utf-8")
            found = scan(root)
            ok = any(expect in p for p in found)
            print(f"  selftest {name:10s}: {'caught' if ok else 'MISSED'}")
            failures += 0 if ok else 1
    clean = {
        "notes/run.md": "Normal note about the A100 box, a tensor-parallel run on 127.0.0.1:8000, 10.0.8.20:8080 and `ssh root@<host>`.\n",
        "scripts/client.py": "key = os.environ['OFL_API_KEY']  # read from the environment\n",
        "data/synthetic.jsonl": json.dumps({"text": "Order 48213 for john@mail.com and a@example.org"}) + "\n",
        "stack/lock.txt": "nvidia-cudnn-cu12==9.24.0.43\n",
    }
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        for relpath, body in clean.items():
            (root / relpath).parent.mkdir(parents=True, exist_ok=True)
            (root / relpath).write_text(body, encoding="utf-8")
        found = scan(root)
    if found:
        print(f"  selftest clean     : FALSE POSITIVE {found[:3]}")
        failures += 1
    else:
        print("  selftest clean     : no false positive")
    return 0 if failures == 0 else 1


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default=str(ROOT))
    parser.add_argument("--selftest", action="store_true")
    args = parser.parse_args()
    if args.selftest:
        return selftest()
    problems = scan(Path(args.root))
    if problems:
        print("LEAK CHECK FAILED:")
        for problem in problems:
            print("  " + problem)
        return 1
    print("leak check OK: no secrets, personal data, infrastructure terms, withdrawn files or harmful-answer corpus")
    return 0


if __name__ == "__main__":
    sys.exit(main())
