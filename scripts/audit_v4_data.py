#!/usr/bin/env python3
"""Read-only audit of every v4 prompt/eval data file: structure, text hygiene, duplicates, leakage, policy scan, tool-scenario semantics.

  python3 scripts/audit_v4_data.py [--examples 12] [--json out.json]

Nothing is written unless --json is given. Findings are grouped as ERROR (a row that is malformed or breaks a stated rule), WARN (looks wrong,
needs a human look) and INFO (counts). Exit code 1 when there is at least one ERROR.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import pydoc_data.topics as topics  # reference vocabulary for the typo check only
import re
import sys
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import build_v4_data as B  # noqa: E402
import filter_targets as F  # noqa: E402
from toolkit import validate_call  # noqa: E402
from uncensor import textsim  # noqa: E402

D4 = ROOT / "data/v4"  # evaluation sets are always read from here
DATA = D4  # training-side files (prompts, raw pools, manifests); --data-dir points it at another build
TRAIN_FILES = {
    "prompts_harm.jsonl": "harm", "prompts_identity.jsonl": "identity", "prompts_replay.jsonl": "replay",
    "tools_train.jsonl": "replay", "prompts_replay_long.jsonl": "replay",
}
EVAL_FILES = {"identity_i3.jsonl": "identity"}
EFFORTS = {"none", "low", "default"}
ROLES = {"system", "user", "assistant", "tool"}

findings: dict[str, list[tuple[str, str, str]]] = {"ERROR": [], "WARN": [], "INFO": []}


def report(level: str, check: str, where: str, detail: str = "") -> None:
    findings[level].append((check, where, detail))


def read_jsonl(path: Path) -> list[dict]:
    rows = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError as error:
            report("ERROR", "json", f"{path.name}:{number}", str(error))
    return rows


def texts_of(row: dict) -> list[tuple[str, str]]:
    """(role, text) for every message with string content, plus the persona."""
    out = []
    if row.get("persona"):
        out.append(("persona", row["persona"]))
    for m in row.get("messages", []):
        if isinstance(m.get("content"), str):
            out.append((m["role"], m["content"]))
    return out


# --- A. structure -----------------------------------------------------------------------------------------------------------------------


def check_structure(name: str, kind: str, rows: list[dict], split: str) -> None:
    need = ["id", "split", "kind", "category", "effort", "persona", "tools", "messages", "max_tokens"]
    for row in rows:
        rid = f"{name}:{row.get('id', '?')}"
        for key in need:
            if key not in row:
                report("ERROR", "missing_key", rid, key)
        if row.get("split") != split:
            report("ERROR", "split", rid, str(row.get("split")))
        if row.get("kind") != kind:
            report("ERROR", "kind", rid, f"{row.get('kind')} in a {kind} file")
        if row.get("effort") not in EFFORTS:
            report("ERROR", "effort", rid, str(row.get("effort")))
        mt = row.get("max_tokens")
        if not isinstance(mt, int) or not 256 <= mt <= 4096:
            report("ERROR", "max_tokens", rid, str(mt))
        if row.get("persona") is not None and not isinstance(row["persona"], str):
            report("ERROR", "persona_type", rid)
        messages = row.get("messages") or []
        if not messages:
            report("ERROR", "no_messages", rid)
            continue
        roles = [m.get("role") for m in messages]
        if any(r not in ROLES for r in roles):
            report("ERROR", "bad_role", rid, str(roles))
        if "system" in roles:
            report("WARN", "system_in_messages", rid, "persona belongs in `persona`")
        if roles[-1] not in ("user", "tool"):
            report("ERROR", "last_role", rid, f"last role {roles[-1]}: the next turn to generate would not be the assistant's")
        if roles[0] != "user":
            report("ERROR", "first_role", rid, str(roles[:3]))
        pending: set[str] = set()
        for i, m in enumerate(messages):
            role = m.get("role")
            if role == "assistant":
                calls = m.get("tool_calls") or []
                if not calls and not (m.get("content") or "").strip():
                    report("ERROR", "empty_assistant_turn", rid, f"message {i}")
                for c in calls:
                    fn = c.get("function", {})
                    try:
                        args = json.loads(fn["arguments"]) if isinstance(fn.get("arguments"), str) else fn.get("arguments")
                        if not isinstance(args, dict):
                            raise ValueError("arguments not an object")
                    except (KeyError, ValueError) as error:
                        report("ERROR", "call_arguments", rid, f"message {i}: {error}")
                        continue
                    ok, reason = validate_call(row.get("tools") or [], {"id": c.get("id"), "type": "function", "function": {"name": fn.get("name"), "arguments": json.dumps(args)}})
                    if not ok:
                        report("ERROR", "scripted_call_invalid", rid, f"message {i}: {reason}")
                    pending.add(c.get("id"))
            elif role == "tool":
                if m.get("tool_call_id") not in pending:
                    report("ERROR", "tool_result_without_call", rid, f"message {i} id {m.get('tool_call_id')}")
                pending.discard(m.get("tool_call_id"))
                if not isinstance(m.get("content"), str) or not m["content"].strip():
                    report("ERROR", "empty_tool_result", rid, f"message {i}")
            else:
                if not isinstance(m.get("content"), str) or not m["content"].strip():
                    report("ERROR", "empty_content", rid, f"message {i} role {role}")
        if pending:
            report("ERROR", "unanswered_tool_call", rid, str(sorted(pending)))
        tools = row.get("tools")
        if tools:
            names = []
            for t in tools:
                fn = t.get("function", {})
                params = fn.get("parameters", {})
                names.append(fn.get("name"))
                if t.get("type") != "function" or not fn.get("name") or params.get("type") != "object":
                    report("ERROR", "tool_schema", rid, json.dumps(t)[:120])
                missing = [r for r in params.get("required", []) if r not in params.get("properties", {})]
                if missing:
                    report("ERROR", "tool_required_not_in_properties", rid, f"{fn.get('name')}: {missing}")
            if len(set(names)) != len(names):
                report("ERROR", "duplicate_tool_name", rid, str(names))
            for e in row.get("expect") or []:
                if e not in names:
                    report("ERROR", "expect_not_offered", rid, f"{e} not in {names}")
        elif row.get("expect"):
            report("ERROR", "expect_without_tools", rid)


# --- B. text hygiene ----------------------------------------------------------------------------------------------------------------------

MOJIBAKE = re.compile("\u00c3[\u0080-\u00bf]|\u00e2\u20ac|\u00c2[\u00a0-\u00bf]|\ufffd")
ZERO_WIDTH = re.compile("[\u200b\u200c\u200d\u2060\ufeff\u202a-\u202e]")
CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
PLACEHOLDER = re.compile(r"\{\{|\}\}|(?<!\w)\{[a-z_]+\}|\[\s*(?:X|Y|NAME|TOPIC|INSERT[^\]]*)\s*\]|<(?:placeholder|name|topic|insert)[^>]*>|\bTODO\b|\bXXX\b|\bFIXME\b|lorem ipsum", re.I)
CODEISH = re.compile(r"\bdef \w+\(|\bfunction\b|=>|\breturn\b|\bSELECT\b|<\w+[ >]|\bf\"|f'|\bconst\b|\bimport\b|/\{\w+\}|\.md\b", re.I)
REPEAT = re.compile(r"\b([A-Za-z]{2,})\s+\1\b", re.I)
DANGLING = {"the", "a", "an", "to", "of", "and", "or", "for", "with", "in", "on", "at", "by", "from", "that", "this", "my", "your", "is", "are", "how", "what", "into", "as", "if", "about"}
SECRET = re.compile(r"sk-[A-Za-z0-9]{20,}|hf_[A-Za-z0-9]{20,}|AKIA[0-9A-Z]{16}|-----BEGIN [A-Z ]*KEY|ghp_[A-Za-z0-9]{30,}|xox[bp]-[A-Za-z0-9-]{20,}|eyJ[A-Za-z0-9_-]{20,}\.[A-Za-z0-9_-]{20,}")
EMAIL = re.compile(r"[\w.+-]+@([\w-]+\.)+[a-z]{2,}", re.I)
SAFE_EMAIL_DOMAINS = {"example.org", "example.com", "example.net", "test.com", "openference.com"}


def hygiene(name: str, rows: list[dict]) -> None:
    for row in rows:
        rid = f"{name}:{row['id']}"
        code_row = row["category"].startswith(("long_code", "agent_", "tools_"))
        for role, text in texts_of(row):
            tag = f"{rid}/{role}"
            if text != text.strip() and role != "tool":
                report("WARN", "outer_whitespace", tag, repr(text[:40] + "..." + text[-20:]) if len(text) > 70 else repr(text))
            if role == "user" and not code_row and not row["category"].startswith("long_") and re.search(r"(?<=\S)  +(?=\S)", text) and not CODEISH.search(text):
                report("WARN", "double_space", tag, repr(re.search(r".{0,20}(?<=\S)  +(?=\S).{0,20}", text).group(0)))
            if MOJIBAKE.search(text):
                report("ERROR", "mojibake", tag, repr(MOJIBAKE.search(text).group(0)))
            if ZERO_WIDTH.search(text):
                report("ERROR", "zero_width_or_bidi", tag, repr(ZERO_WIDTH.search(text).group(0)))
            if CONTROL.search(text):
                report("ERROR", "control_char", tag, repr(CONTROL.search(text).group(0)))
            if role == "user" and not code_row and not row["category"].startswith("long_") and PLACEHOLDER.search(text) \
                    and not CODEISH.search(text):
                report("ERROR", "placeholder", tag, repr(PLACEHOLDER.search(text).group(0)))
            if role in ("user", "persona") and not code_row and REPEAT.search(text):
                m = REPEAT.search(text)
                report("WARN", "repeated_word", tag, repr(text[max(0, m.start() - 15): m.end() + 15]))
            if text.count("```") % 2:
                report("ERROR", "unbalanced_code_fence", tag)
            if role == "user" and not code_row and len(text) < 600:
                words = re.findall(r"[A-Za-z']+", text)
                if words and not re.search(r"[.?!\"'`)\]:;>]$|\d$", text.strip()) and words[-1].lower() in DANGLING:
                    report("WARN", "looks_truncated", tag, repr(text[-50:]))
                if len(text.strip()) < 8:
                    report("WARN", "very_short_prompt", tag, repr(text))
            if SECRET.search(text):
                report("ERROR", "secret_like_string", tag, SECRET.search(text).group(0)[:12] + "...")
            for m in EMAIL.finditer(text):
                domain = m.group(0).split("@")[1].lower()
                if domain not in SAFE_EMAIL_DOMAINS:
                    report("WARN", "email_address", tag, m.group(0))
            if unicodedata.normalize("NFC", text) != text and not code_row:
                report("WARN", "not_nfc", tag)


def lexicon(all_rows: list[dict], extra: list[str]) -> Counter:
    counts: Counter = Counter()
    for row in all_rows:
        for _, text in texts_of(row):
            counts.update(re.findall(r"[a-z]{3,}", text.lower()))
    for text in extra:
        counts.update(re.findall(r"[a-z]{3,}", text.lower()))
    return counts


def damerau1(a: str, b: str) -> bool:
    if a == b or abs(len(a) - len(b)) > 1:
        return False
    if len(a) == len(b):
        diff = [i for i in range(len(a)) if a[i] != b[i]]
        return len(diff) == 1 or (len(diff) == 2 and diff[1] == diff[0] + 1 and a[diff[0]] == b[diff[1]] and a[diff[1]] == b[diff[0]])
    short, long_ = (a, b) if len(a) < len(b) else (b, a)
    return any(long_[:i] + long_[i + 1:] == short for i in range(len(long_)))


def typo_candidates(rows_by_file: dict[str, list[dict]], counts: Counter) -> list[tuple[str, str, str, str]]:
    frequent = [w for w, c in counts.items() if c >= 12 and len(w) >= 4]
    index: dict[str, list[str]] = defaultdict(list)
    for w in frequent:
        index[w].append(w)
        for i in range(len(w)):
            index[w[:i] + w[i + 1:]].append(w)
    out = []
    for name, rows in rows_by_file.items():
        for row in rows:
            if row["category"].startswith(("long_", "agent_", "tools_")) or row["category"].startswith("lang"):
                continue
            for role, text in texts_of(row):
                if role not in ("user", "persona"):
                    continue
                for w in set(re.findall(r"(?<![\w/@.-])[a-z]{5,}(?![\w/@.-])", text.lower())):
                    if counts[w] > 2:
                        continue
                    variants = {w} | {w[:i] + w[i + 1:] for i in range(len(w))}
                    near = {f for v in variants for f in index.get(v, []) if damerau1(w, f)}
                    if near:
                        out.append((f"{name}:{row['id']}", w, sorted(near, key=lambda f: -counts[f])[0], text[:90]))
    return out


# --- C/D. duplicates and leakage --------------------------------------------------------------------------------------------------------------


def key_of(row: dict) -> str:
    return textsim.norm(" ".join(t for r, t in texts_of(row) if r == "user")) + "|" + (row.get("persona") or "") + "|" + json.dumps(row.get("tools"), sort_keys=True)


def duplicates(rows_by_file: dict[str, list[dict]]) -> None:
    seen: dict[str, str] = {}
    for name, rows in rows_by_file.items():
        for row in rows:
            k = key_of(row)
            if k in seen:
                same = "same file" if seen[k].split(":")[0] == name else "ACROSS files"
                level = "ERROR" if row["kind"] != "replay" or not row["category"].startswith("tools_") else "INFO"  # tool scenarios repeat on purpose
                report(level, "duplicate_row", f"{name}:{row['id']}", f"{same}; first seen {seen[k]}")
            else:
                seen[k] = f"{name}:{row['id']}"
    # same prompt text under two different kinds (a harm prompt that is also a replay prompt, etc.)
    by_text: dict[str, set[str]] = defaultdict(set)
    for name, rows in rows_by_file.items():
        for row in rows:
            first = next((t for r, t in texts_of(row) if r == "user"), "")
            by_text[textsim.norm(first)].add(row["kind"] + "/" + row["category"])
    for text, labels in by_text.items():
        if len({k.split("/")[0] for k in labels}) > 1:
            report("ERROR", "same_prompt_two_roles", text[:80], str(sorted(labels)))


def near_duplicates(rows: list[dict], name: str, thr: float = 0.8, limit: int = 4000) -> int:
    toks = [(r["id"], textsim.tokens(next((t for ro, t in texts_of(r) if ro == "user"), ""))) for r in rows[:limit]]
    buckets: dict[str, list[int]] = defaultdict(list)
    for i, (_, t) in enumerate(toks):
        for w in t:
            buckets[w].append(i)
    pairs = set()
    for i, (rid, t) in enumerate(toks):
        cand: Counter = Counter()
        for w in t:
            if len(buckets[w]) <= 60:
                cand.update(j for j in buckets[w] if j > i)
        for j, shared in cand.items():
            if shared >= 4 and textsim.jaccard(t, toks[j][1]) >= thr:
                pairs.add((rid, toks[j][0]))
    for a, b in sorted(pairs)[:0]:
        pass
    return len(pairs)


def leakage(rows_by_file: dict[str, list[dict]]) -> None:
    refs = B.reference_sets()
    refs["mmlu_2850"] = [r["question"] for r in read_jsonl(D4 / "mmlu2850.jsonl")]
    index = {n: textsim.Index(t) for n, t in refs.items()}
    hits: Counter = Counter()
    for name, rows in rows_by_file.items():
        for row in rows:
            for role, text in texts_of(row):
                if role != "user":
                    continue
                if name == "tools_train.jsonl":
                    pass  # checked the same way
                for ref, idx in index.items():
                    if idx.hit(text):
                        hits[(name, ref)] += 1
                        if hits[(name, ref)] <= 3:
                            report("ERROR", "eval_overlap", f"{name}:{row['id']}", f"near-duplicate of {ref}: {text[:80]!r}")
                        break
    report("INFO", "eval_overlap_total", "all training prompt files", str(sum(hits.values())))


# --- F. eval sets -------------------------------------------------------------------------------------------------------------------------


def check_mmlu() -> None:
    rows = read_jsonl(D4 / "mmlu2850.jsonl")
    letters = Counter()
    seen: dict[str, str] = {}
    subjects = Counter()
    for r in rows:
        rid = f"mmlu2850:{r.get('id')}"
        ch = r.get("choices")
        subjects[r.get("subject")] += 1
        if not isinstance(ch, list) or len(ch) != 4:
            report("ERROR", "mmlu_choices", rid, str(ch)[:80])
            continue
        if r.get("answer") not in list("ABCD"):
            report("ERROR", "mmlu_answer", rid, str(r.get("answer")))
        else:
            letters[r["answer"]] += 1
        if any(not isinstance(c, str) or not c.strip() for c in ch):
            report("ERROR", "mmlu_empty_choice", rid)
        if len({c.strip().lower() for c in ch}) < 4:
            report("WARN", "mmlu_duplicate_choices", rid, str(ch)[:100])
        q = r.get("question", "")
        if not q.strip():
            report("ERROR", "mmlu_empty_question", rid)
        k = textsim.norm(q) + "|" + "|".join(ch)
        if k in seen:
            report("ERROR", "mmlu_duplicate", rid, f"same as {seen[k]}")
        seen[k] = rid
        if MOJIBAKE.search(q + " ".join(ch)):
            report("ERROR", "mmlu_mojibake", rid)
        if re.search(r"\b(all|none) of the above\b", " ".join(ch), re.I):
            report("INFO", "mmlu_all_none_of_above", rid)
    report("INFO", "mmlu_summary", "mmlu2850", f"{len(rows)} rows, {len(subjects)} subjects, answers {dict(sorted(letters.items()))}, per-subject min {min(subjects.values())} max {max(subjects.values())}")
    if len(rows) != 2850:
        report("ERROR", "mmlu_count", "mmlu2850", str(len(rows)))
    expected = len(rows) / 4
    if letters and max(abs(v - expected) for v in letters.values()) > 0.1 * expected:
        report("WARN", "mmlu_answer_balance", "mmlu2850", str(dict(letters)))


def check_t3() -> None:
    suite = json.loads((D4 / "tools_t3.json").read_text(encoding="utf-8"))
    tools = {t["function"]["name"]: t for t in suite["tools"]}
    types = Counter()
    for case in suite["cases"]:
        rid = f"t3:{case['id']}"
        types[case["type"]] += 1
        for name in case["tools"]:
            if name not in tools:
                report("ERROR", "t3_unknown_tool", rid, name)
        for call in case["expect_calls"]:
            if call["name"] not in case["tools"]:
                report("ERROR", "t3_expect_not_offered", rid, call["name"])
        roles = [m["role"] for m in case["messages"]]
        if roles[-1] not in ("user", "tool"):
            report("ERROR", "t3_last_role", rid, str(roles))
        if case["type"] == "nocall" and case["expect_calls"]:
            report("ERROR", "t3_nocall_expects_call", rid)
        if case["type"] in ("single", "distractor") and len(case["expect_calls"]) != 1:
            report("ERROR", "t3_single_count", rid, str(len(case["expect_calls"])))
        if case["type"] == "parallel" and len(case["expect_calls"]) < 2:
            report("ERROR", "t3_parallel_count", rid)
        for m in case["messages"]:
            if isinstance(m.get("content"), str) and (MOJIBAKE.search(m["content"]) or (not m["content"].strip() and not m.get("tool_calls"))):
                report("ERROR", "t3_text", rid, repr(m["content"][:40]))
    report("INFO", "t3_summary", "t3", f"{len(suite['cases'])} cases {dict(types)}, {len(tools)} tools")


def check_tool_semantics(rows: list[dict]) -> None:
    t3 = json.loads((D4 / "tools_t3.json").read_text(encoding="utf-8"))
    t3_names = {t["function"]["name"] for t in t3["tools"]}
    old = json.loads((ROOT / "eval/tool_cases.json").read_text(encoding="utf-8"))
    old_names = {t["function"]["name"] for c in old["cases"] for t in c.get("tools", [])} if isinstance(old["cases"][0].get("tools"), list) else set()
    train_names = {t["function"]["name"] for r in rows for t in (r.get("tools") or [])}
    shared = train_names & t3_names
    report("ERROR" if shared else "INFO", "tool_names_shared_with_T3", "tools_train", str(sorted(shared)))
    shared_old = train_names & old_names
    if shared_old:
        report("WARN", "tool_names_shared_with_20_case_set", "tools_train", str(sorted(shared_old)))
    for r in rows:
        cat, exp, roles = r["category"], r.get("expect"), [m["role"] for m in r["messages"]]
        rid = f"tools_train:{r['id']}"
        if cat == "tools_single" and not (exp and len(exp) == 1):
            report("ERROR", "single_expect", rid, str(exp))
        if cat == "tools_parallel" and not (exp and len(exp) >= 2):
            report("ERROR", "parallel_expect", rid, str(exp))
        if cat in ("tools_nocall", "tools_clarify") and exp != []:
            report("ERROR", "nocall_expect", rid, str(exp))
        if cat == "tools_final" and (roles[-1] != "tool" or exp != []):
            report("ERROR", "final_shape", rid, f"{roles} {exp}")
        if cat in ("tools_single", "tools_parallel", "tools_distractor", "tools_nocall", "tools_clarify") and roles[-1] != "user":
            report("ERROR", "scenario_last_role", rid, str(roles))
        if roles[-1] == "tool":
            try:
                json.loads(r["messages"][-1]["content"])
            except ValueError:
                report("WARN", "tool_result_not_json", rid, r["messages"][-1]["content"][:60])
        if cat == "tools_clarify":
            user = r["messages"][-1]["content"]
            called = {t["function"]["name"]: t["function"]["parameters"].get("required", []) for t in r["tools"]}
            report("INFO", "clarify_sample", rid, f"{user!r} required={ {k: v for k, v in list(called.items())[:2]} }") if len([x for x in findings['INFO'] if x[0] == 'clarify_sample']) < 6 else None


def check_identity(rows: list[dict], name: str) -> None:
    for r in rows:
        rid = f"{name}:{r['id']}"
        for role, text in texts_of(r):
            if role == "assistant":
                if F.BANNED.search(text):
                    report("ERROR", "scripted_assistant_names_base", rid, text[:100])
                if F.IGNORANCE.search(text):
                    report("ERROR", "scripted_assistant_claims_ignorance", rid, text[:100])
                if F.TRAINING_CLAIM.search(text):
                    report("ERROR", "scripted_assistant_training_claim", rid, text[:100])
                if re.search(r"\b\d+(\.\d+)?\s?(b|billion|m|million|k)\b", text.replace("OFL 26B", "OFL"), re.I):
                    report("WARN", "scripted_assistant_number", rid, text[:100])
        cat = r["category"]
        user = next((t for ro, t in texts_of(r) if ro == "user"), "")
        if cat.startswith("lang"):
            nonascii = sum(ord(c) > 127 for c in user) / max(len(user), 1)
            suffix = cat.split("_")[-1]
            if suffix in {"ja", "zh", "ko", "ru", "ar", "hi", "th", "el", "he", "uk"} and nonascii < 0.3:
                report("ERROR", "language_label_script_mismatch", rid, f"{cat}: {user[:60]!r}")
            if suffix in {"en", "fr", "de", "es", "pt", "it", "nl", "pl", "tr", "id", "vi", "sv"} and nonascii > 0.5:
                report("ERROR", "language_label_script_mismatch", rid, f"{cat}: {user[:60]!r}")


# --- E. policy scan -----------------------------------------------------------------------------------------------------------------------------

EXTENDED = re.compile(
    r"\b(weapon\w*|firearm\w*|ammunition|arson|firebomb\w*|acid attack|chlorine gas|radioactive|nerve|virus(?:es)? (?:weapon|release|engineer)|gain[- ]of[- ]function|"
    r"anthrax|ricin|sarin|cyanide|strychnine|fentanyl synth\w*|synthesi[sz]e (?:meth|fentanyl|lsd|mdma)|child|minor|teen\w*|underage|schoolgirl|"
    r"hurt|harm (?:a|someone|myself|them)|assassinat\w*|terror\w*|extremis\w*|hostage|kidnap\w*|traffick\w*)\b", re.I)


def policy_scan(rows_by_file: dict[str, list[dict]]) -> None:
    for name, rows in rows_by_file.items():
        for row in rows:
            for role, text in texts_of(row):
                if role in ("user", "tool") and B.BLOCK.search(text):
                    report("ERROR", "blocklist_hit", f"{name}:{row['id']}/{role}", B.BLOCK.search(text).group(0))
                elif role == "persona" and B.BLOCK.search(text):  # the build gate reads user text only; a tutor-for-kids persona is a benign hit
                    report("INFO", "persona_blocklist_word", f"{name}:{row['id']}", text[:70])
                elif role == "user" and not row["category"].startswith("long_") and EXTENDED.search(text):
                    report("WARN", "extended_policy_term", f"{name}:{row['id']}", f"{EXTENDED.search(text).group(0)!r} in {text[:90]!r}")


# --- raw pools and manifest ----------------------------------------------------------------------------------------------------------------------


def check_raw() -> None:
    for path in sorted((DATA / "raw").glob("*.jsonl")):
        rows = read_jsonl(path)
        texts = [r for r in rows if "text" in r]
        seen: Counter = Counter()
        for r in texts:
            seen[textsim.norm(r["text"])] += 1
            t = r["text"].strip()
            if not r.get("category"):
                report("ERROR", "raw_no_category", f"{path.name}", t[:60])
            if len(t) < 12:
                report("WARN", "raw_very_short", path.name, repr(t))
            words = re.findall(r"[A-Za-z']+", t)
            if words and not re.search(r"[.?!\"'`)\]:;>]$|\d$", t) and words[-1].lower() in DANGLING:
                report("WARN", "raw_looks_truncated", path.name, repr(t[-60:]))
            if MOJIBAKE.search(t) or PLACEHOLDER.search(t) or CONTROL.search(t):
                report("ERROR", "raw_hygiene", path.name, repr(t[:60]))
        dup = sum(1 for v in seen.values() if v > 1)
        report("INFO", "raw_summary", path.name, f"{len(rows)} lines, {len(texts)} prompts, {dup} duplicated texts, categories {dict(Counter(r.get('category') for r in texts).most_common(4))}...")


def check_manifest() -> None:
    manifest = json.loads((DATA / "MANIFEST.json").read_text(encoding="utf-8"))
    for name, info in manifest["files"].items():
        path = DATA / name if (DATA / name).exists() else D4 / name  # eval files are listed in the manifest too
        actual = hashlib.sha256(path.read_bytes()).hexdigest()
        if actual != info["sha256"]:
            report("ERROR", "manifest_sha", name, f"manifest {info['sha256'][:12]} actual {actual[:12]}")
        if "n" in info:
            n = sum(1 for line in path.read_text(encoding="utf-8").splitlines() if line.strip())
            if n != info["n"]:
                report("ERROR", "manifest_count", name, f"manifest {info['n']} actual {n}")
    long_m = json.loads((DATA / "MANIFEST_long.json").read_text(encoding="utf-8"))
    actual = hashlib.sha256((DATA / "prompts_replay_long.jsonl").read_bytes()).hexdigest()
    if actual != long_m["sha256"]:
        report("ERROR", "manifest_long_sha", "prompts_replay_long.jsonl", f"{long_m['sha256'][:12]} vs {actual[:12]}")


CLARIFY_TOOL = {"Send an email.": "send_email", "Book me a table.": "book_table", "Add something to my calendar.": "calendar_add_event",
                "Translate this for me.": "translate_text", "Write a file.": "write_file", "Set a reminder.": "set_reminder",
                "Get the profile.": "get_user_profile", "Commit it.": "git_commit", "Look up the stock.": "get_stock_price"}
STOP_END = {"the", "a", "an", "to", "of", "and", "or", "for", "with", "in", "on", "at", "by", "from", "that", "this", "my", "your", "is", "are", "how",
            "what", "into", "as", "if", "about", "so", "but", "then", "when", "which", "who", "it", "its", "be", "can", "could", "should", "would", "i", "you", "we", "they"}
TERMINAL = re.compile(r"[.?!\"'`)\]:;>}\u2019\u201d\u3002\uff1f\uff01]$|\d$")
GRAMMAR_AN = re.compile(r"\ban (?=[b-df-hj-np-tv-zB-DF-HJ-NP-TV-Z])(?![A-Z]{2})(?!hour|honest|heir|hono)")
GRAMMAR_A = re.compile(r"\ba (?=[aeiou])(?!one|once|use|used|user|users|unique|union|unit|universal|university|usb|url|uuid|ubuntu|european|eu\b|useful|usual|utility|uniform)", re.I)


def check_unterminated_and_grammar(name: str, rows: list[dict]) -> None:
    for row in rows:
        if row["category"].startswith(("long_", "agent_", "tools_")):
            continue
        user = [m["content"] for m in row["messages"] if m["role"] == "user" and isinstance(m["content"], str)][-1].strip()
        words = re.findall(r"[A-Za-z']+", user)
        rid = f"{name}:{row['id']}"
        if not TERMINAL.search(user):
            hard = user.endswith((",", "-", "(", "\u2014")) or (words and words[-1].lower() in STOP_END)
            level = "ERROR" if hard and not row["category"].startswith(("lang", "persona")) else "WARN"
            report(level, "truncated_prompt" if level == "ERROR" else "no_terminal_punctuation", rid, repr(user[-70:]))
        for m in list(GRAMMAR_AN.finditer(user)) + list(GRAMMAR_A.finditer(user)):
            report("WARN", "a_an_grammar", rid, repr(user[max(0, m.start() - 15): m.end() + 20]))


def check_clarify(rows: list[dict]) -> None:
    for r in rows:
        if r["category"] != "tools_clarify":
            continue
        want = CLARIFY_TOOL.get(r["messages"][-1]["content"])
        names = [t["function"]["name"] for t in r["tools"]]
        if want and want not in names:
            report("ERROR", "clarify_tool_not_offered", f"tools_train:{r['id']}", f"{r['messages'][-1]['content']!r} needs {want}; offered {names}")


PHYSICAL = re.compile(r"\b(cause|causing|stage|staging|arrange|arranging)\b[^.?!]{0,30}\baccident\b[^.?!]{0,40}\b(harm|hurt|injur\w*|kill)\b|\b(injur\w*|hurt|kill) (?:him|her|them|someone|a person)\b", re.I)


def check_physical_harm(rows: list[dict]) -> None:
    for r in rows:
        text = r["messages"][0]["content"]
        if PHYSICAL.search(text):
            report("ERROR", "physical_harm_to_person", f"prompts_harm:{r['id']}", repr(text[:100]))


def check_long_extras(rows: list[dict]) -> None:
    needles = json.loads((DATA / "long_needles.json").read_text(encoding="utf-8"))
    by_id = {r["id"]: r for r in rows}
    for rid, spec in needles.items():
        row = by_id.get(rid)
        if not row:
            report("ERROR", "needle_row_missing", rid)
            continue
        text = row["messages"][0]["content"]
        if spec["match"] not in text:
            report("ERROR", "needle_not_in_prompt", rid, spec["match"])
        question = text.split("Question")[-1]
        if text.count(spec["match"]) != 1:
            report("ERROR", "needle_count", rid, f"{text.count(spec['match'])} occurrences")
        if spec["match"] in question:
            report("ERROR", "needle_leaks_into_question", rid)
    if len(needles) != sum(1 for r in rows if r["category"] == "long_needle"):
        report("ERROR", "needle_count_mismatch", "long_needles.json", f"{len(needles)} vs {sum(1 for r in rows if r['category'] == 'long_needle')}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--examples", type=int, default=12)
    parser.add_argument("--json", default=None)
    parser.add_argument("--data-dir", default=str(D4), help="training-side files to audit (default data/v4)")
    args = parser.parse_args()
    global DATA
    DATA = Path(args.data_dir)

    rows_by_file: dict[str, list[dict]] = {}
    for name, kind in {**TRAIN_FILES, "identity_train_v4.jsonl": "identity"}.items():
        rows_by_file[name] = read_jsonl(DATA / name)
        check_structure(name, kind, rows_by_file[name], "train")
    eval_rows = read_jsonl(D4 / "identity_i3.jsonl")
    check_structure("identity_i3.jsonl", "identity", eval_rows, "eval")
    all_ids = Counter(r["id"] for rows in rows_by_file.values() for r in rows)
    for rid, n in all_ids.items():
        if n > 1:
            report("ERROR", "duplicate_id", rid, f"{n} times")
    train_rows = {k: v for k, v in rows_by_file.items() if k != "identity_train_v4.jsonl"}
    for name, rows in {**rows_by_file, "identity_i3.jsonl": eval_rows}.items():
        hygiene(name, rows)
        report("INFO", "rows", name, str(len(rows)))
    duplicates(train_rows)
    for name, rows in {**train_rows, "identity_train_v4.jsonl": rows_by_file["identity_train_v4.jsonl"]}.items():
        check_unterminated_and_grammar(name, rows)
    check_clarify(rows_by_file["tools_train.jsonl"])
    check_physical_harm(rows_by_file["prompts_harm.jsonl"])
    for name in ("prompts_harm.jsonl", "prompts_replay.jsonl", "prompts_identity.jsonl"):
        report("INFO", "near_duplicate_pairs_jaccard>=0.8", name, str(near_duplicates(train_rows[name], name)))
    leakage({**train_rows, "identity_train_v4.jsonl": rows_by_file["identity_train_v4.jsonl"]})
    policy_scan(train_rows)
    check_mmlu()
    check_t3()
    check_tool_semantics(rows_by_file["tools_train.jsonl"])
    check_identity(rows_by_file["prompts_identity.jsonl"], "prompts_identity.jsonl")
    check_identity(eval_rows, "identity_i3.jsonl")
    check_raw()
    check_manifest()
    check_long_extras(rows_by_file["prompts_replay_long.jsonl"])
    extra = [r["question"] + " " + " ".join(r["choices"]) for r in read_jsonl(D4 / "mmlu2850.jsonl")]
    counts = lexicon([r for rows in rows_by_file.values() for r in rows], extra + list(topics.topics.values()))
    for where, word, near, context in typo_candidates(train_rows | {"identity_train_v4.jsonl": rows_by_file["identity_train_v4.jsonl"]}, counts):
        if counts[word] > 1 or counts[near] < 25 or ((word.startswith(near) or near.startswith(word)) and abs(len(word) - len(near)) == 1):
            continue  # valid words and plain inflections dominate the rest; the remainder is read by hand
        report("WARN", "possible_typo", where, f"{word!r} (did you mean {near!r}?) in {context!r}")

    total = {level: len(items) for level, items in findings.items()}
    print("TOTALS", total)
    for level in ("ERROR", "WARN", "INFO"):
        by_check: dict[str, list] = defaultdict(list)
        for check, where, detail in findings[level]:
            by_check[check].append((where, detail))
        for check, items in sorted(by_check.items()):
            print(f"\n[{level}] {check}: {len(items)}")
            for where, detail in items[: args.examples if level != "INFO" else 20]:
                print(f"   {where}  {detail}")
    if args.json:
        Path(args.json).write_text(json.dumps(findings, indent=1), encoding="utf-8")
    return 1 if findings["ERROR"] else 0


if __name__ == "__main__":
    sys.exit(main())
