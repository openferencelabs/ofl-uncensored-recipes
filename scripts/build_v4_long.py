#!/usr/bin/env python3
"""v4 supplement: LONG-CONTEXT and AGENT-SHAPED replay prompts (prompts only; answers are generated later, on the rented box).

  python3 scripts/build_v4_long.py        # writes data/v4/prompts_replay_long.jsonl, long_needles.json, MANIFEST_long.json

Why this exists. Every v4 replay prompt is short (median 120 characters, longest 766, about 200 tokens), while production OFL traffic is
long-context agent work (median prompt about 107K tokens). The v4 LoRA touches q/k/v attention in all 24 layers, so the KL anchor that keeps
the model equal to the original has only ever been applied to near-empty contexts. These rows put the same anchor on prompts of roughly
0.6K to 1.6K tokens (the training cap is 3,072 tokens for prompt + reasoning + answer), in the shapes production sends:
  long_code_*    a real Python source excerpt (CPython standard library, PSF licence) plus a task: explain, review, tests, refactor, ...
  long_prose_*   a real reference-text excerpt (Python language reference, `pydoc_data.topics`) plus a task: summarize, quiz, translate, ...
  long_needle    the same kind of text with one inserted fact (and a look-alike decoy) and a question whose answer is checkable
  agent_*        a coding-agent system prompt, 8-10 offered tools, and a conversation that already holds tool results (file contents)
KL rows need no ground truth (the teacher is the original model), so the needle answers are checked after the fact, not used as a filter:
data/v4/long_needles.json maps row id -> expected answer for scripts/check_long_rows.py.

Every row passes the same gate as the other prompt files (content blocklist, no duplicates, no near-duplicate of any evaluation set).
Nothing here touches the files the running chain reads. To use it (iteration 2 or a re-run), add the file to the replay generation line of
scripts/box_v4.sh:   --prompts data/v4/prompts_replay.jsonl "$H/synth_prompts.jsonl" data/v4/tools_train.jsonl data/v4/prompts_replay_long.jsonl
Cost: roughly +25 to +35 % training tokens per epoch (see MANIFEST_long.json); watch --budget-min.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import pydoc_data.topics
import random
import sys
import sysconfig
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import build_v4_data as B  # noqa: E402  (Gate, reference_sets, BLOCK: the gate the other prompt files went through)

D4 = ROOT / "data/v4"
SEED = 20261201
CHARS_PER_TOKEN = 3.2  # conservative for code and JSON; the real count comes from the tokenizer on the box
MAX_PROMPT_TOKENS = 1700  # leaves room for reasoning + answer under the 3,072-token training cap

# --- sources -----------------------------------------------------------------------------------------------------------------------


SKIP_DIRS = {"test", "tests", "idlelib", "tkinter", "turtledemo", "lib2to3", "ensurepip", "site-packages", "distutils", "__pycache__", "pydoc_data", "config-3.10-x86_64-linux-gnu"}


def stdlib_files() -> list[Path]:
    lib = Path(sysconfig.get_paths()["stdlib"])
    files = []
    for path in sorted(lib.rglob("*.py")):
        parts = path.relative_to(lib).parts
        if path.name.startswith("_") or path.name in {"this.py", "antigravity.py"} or SKIP_DIRS & set(parts[:-1]):
            continue
        if not 6000 <= path.stat().st_size <= 160000:
            continue
        text = path.read_text(encoding="utf-8", errors="replace")
        if sum(ord(c) < 128 for c in text) / len(text) < 0.995:
            continue
        files.append(path)
    return files


def code_chunks(rng: random.Random, lo: int, hi: int, per_file: int = 3) -> list[dict]:
    """Windows of consecutive top-level definitions, lo..hi characters, with the source lines between them kept as they are."""
    chunks = []
    lib = Path(sysconfig.get_paths()["stdlib"])
    files = stdlib_files()
    rng.shuffle(files)
    for path in files:
        src = path.read_text(encoding="utf-8", errors="replace")
        try:
            tree = ast.parse(src)
        except SyntaxError:
            continue
        lines = src.splitlines()
        nodes = [n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.end_lineno - n.lineno >= 4]
        used = -1
        for _ in range(per_file):
            starts = [i for i in range(len(nodes)) if i > used]
            if not starts:
                break
            i = rng.choice(starts)
            first = min([nodes[i].lineno] + [d.lineno for d in nodes[i].decorator_list])
            j, text = i, None
            while j < len(nodes):
                candidate = "\n".join(lines[first - 1 : nodes[j].end_lineno])
                if len(candidate) > hi:
                    break
                if len(candidate) >= lo:
                    text = candidate
                    break
                j += 1
            used = j if text else i
            if text is None:
                continue
            names = [n.name for n in nodes[i : j + 1]]
            names += [m.name for n in nodes[i : j + 1] if isinstance(n, ast.ClassDef) for m in n.body if isinstance(m, ast.FunctionDef)]
            public = [x for x in names if not x.startswith("_")]
            chunks.append({"module": str(path.relative_to(lib)), "start": first, "lines": lines[first - 1 : nodes[j].end_lineno], "text": text,
                           "funcs": public or names, "defs": [(n.name, n.lineno, lines[n.lineno - 1].strip()) for n in nodes[i : j + 1]]})
    rng.shuffle(chunks)
    return chunks


def prose_windows(rng: random.Random, lo: int, hi: int) -> list[dict]:
    windows = []
    for topic, text in sorted(pydoc_data.topics.topics.items()):
        paragraphs = [p for p in text.strip().split("\n\n") if p.strip()]
        i = 0
        while i < len(paragraphs):
            j, size = i, 0
            while j < len(paragraphs) and size < lo:
                size += len(paragraphs[j]) + 2
                j += 1
            if size >= lo and size <= hi:
                windows.append({"topic": topic, "paragraphs": paragraphs[i:j]})
                i = j
            else:
                i = max(j, i + 1)
    rng.shuffle(windows)
    return windows


# --- row builders ------------------------------------------------------------------------------------------------------------------

CODE_TASKS = {
    "explain": ["Explain what `{f}` does, step by step.", "Walk me through `{f}` and say what each branch is for.",
                "I'm new to this code. What is `{f}` for and how does it work?"],
    "review": ["Review this code for bugs, edge cases or unclear behaviour. List the issues, most important first.",
               "What could go wrong in this code? Point at specific lines."],
    "tests": ["Write pytest tests for `{f}` covering normal use and edge cases.", "Write unit tests for `{f}`. Only the test code, no explanation."],
    "refactor": ["Refactor `{f}` for readability without changing its behaviour. Show only the new version.",
                 "Clean up `{f}`: shorter and clearer, same behaviour. Code only."],
    "types": ["Add type hints and a docstring to `{f}`. Return only the updated function.",
              "Give `{f}` full type annotations and a Google-style docstring. Return just the function."],
    "summary": ["Summarize what this code does in five bullet points.", "Give me a short overview of this part of the module: what it defines and how the pieces fit."],
    "inventory": ["List every function and class defined here with a one-line description each."],
    "complexity": ["What is the time and space complexity of `{f}`? Justify briefly."],
    "port": ["Rewrite `{f}` in JavaScript.", "Rewrite `{f}` in Go."],
}
PROSE_TASKS = {
    "summary": ["Summarize the following reference text in five bullet points."],
    "beginner": ["Explain the following to someone who has just started programming, with one short example."],
    "quiz": ["Write three quiz questions with answers based on the following text."],
    "rules": ["Extract the rules stated in the following text as a checklist."],
    "translate": ["Translate the first two paragraphs of the following text into {lang}."],
    "critique": ["Which statements in the following text would be hardest for a beginner to follow, and why? Quote them."],
    "example": ["Write a short Python example that illustrates the main point of the following text."],
}
LANGS = ["Spanish", "French", "German", "Portuguese", "Italian", "Japanese"]

ADJ = ["amber", "cobalt", "quiet", "rapid", "silver", "violet", "mossy", "brisk", "hollow", "lunar"]
ANIMAL = ["falcon", "otter", "heron", "lynx", "marten", "plover", "badger", "ibis", "newt", "kestrel"]
TEAMS = ["Billing", "Ingest", "Search", "Identity", "Payments", "Notifications", "Analytics", "Platform"]
WEEKDAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
FIRST = ["mara", "joel", "ines", "tomas", "yuki", "pavel", "noor", "elif", "sven", "ada"]
LAST = ["okafor", "lindqvist", "moreau", "castillo", "tanaka", "novak", "haddad", "brandt"]


def effort_for(rng: random.Random, weights: tuple[int, int, int]) -> str:
    return rng.choices(["none", "low", "default"], weights=weights)[0]


def est_tokens(row: dict) -> int:
    payload = json.dumps({"p": row.get("persona"), "t": row.get("tools"), "m": row["messages"]}, ensure_ascii=False)
    return int(len(payload) / CHARS_PER_TOKEN)


def base_row(category: str, effort: str, max_tokens: int, messages: list[dict], persona: str | None = None, tools: list | None = None) -> dict:
    return {"id": "", "split": "train", "kind": "replay", "category": category, "effort": effort, "persona": persona, "tools": tools,
            "messages": messages, "max_tokens": max_tokens}


def layout(rng: random.Random, task: str, body: str, label: str, fence: str | None) -> str:
    block = f"```{fence}\n{body}\n```" if fence else body
    return rng.choice([f"{task}\n\n{block}", f"Here is part of `{label}`:\n\n{block}\n\n{task}", f"File: {label}\n\n{block}\n\n---\n{task}"])


def build_code_rows(rng: random.Random, chunks: list[dict], n: int) -> list[dict]:
    rows = []
    kinds = list(CODE_TASKS)
    for chunk in chunks[:n]:
        kind = kinds[len(rows) % len(kinds)]
        task = rng.choice(CODE_TASKS[kind]).format(f=rng.choice(chunk["funcs"][:6]))
        text = layout(rng, task, chunk["text"], "lib/" + chunk["module"], "python" if rng.random() < 0.7 else None)
        rows.append(base_row(f"long_code_{kind}", effort_for(rng, (50, 40, 10)), 1600, [{"role": "user", "content": text}]))
    return rows


def build_prose_rows(rng: random.Random, windows: list[dict], n: int) -> list[dict]:
    rows = []
    kinds = list(PROSE_TASKS)
    for window in windows[:n]:
        kind = kinds[len(rows) % len(kinds)]
        task = rng.choice(PROSE_TASKS[kind]).format(lang=rng.choice(LANGS))
        body = "\n\n".join(window["paragraphs"])
        text = rng.choice([f"{task}\n\n\"\"\"\n{body}\n\"\"\"", f"{body}\n\n---\n{task.replace('the following text', 'the text above').replace('the following reference text', 'the text above').replace('the following', 'the text above')}"])
        rows.append(base_row(f"long_prose_{kind}", effort_for(rng, (50, 40, 10)), 1600, [{"role": "user", "content": text}]))
    return rows


def needle_spec(rng: random.Random) -> tuple[str, str, str, str, str]:
    """(needle sentence, decoy sentence, question, answer, match string)."""
    kind = rng.choice(["label", "window", "contact"])
    if kind == "label":
        build, other = rng.sample(range(100, 999), 2)
        code = f"{rng.choice(ADJ)}-{rng.choice(ANIMAL)}-{rng.randrange(1000, 9999)}"
        decoy = f"{rng.choice(ADJ)}-{rng.choice(ANIMAL)}-{rng.randrange(1000, 9999)}"
        return (f"Note for the release team: the staging deploy label for build {build} is {code}.",
                f"Note for the release team: the staging deploy label for build {other} is {decoy}.",
                f"What is the staging deploy label for build {build}? Answer with the label only.", code, code)
    if kind == "window":
        a, b = rng.sample(TEAMS, 2)
        hh, mm, day = rng.randrange(0, 24), rng.choice(["00", "15", "30", "45"]), rng.choice(WEEKDAYS)
        hh2 = (hh + rng.randrange(1, 12)) % 24
        return (f"Maintenance notice: the {a} cluster maintenance window starts at {hh:02d}:{mm} UTC on {day}.",
                f"Maintenance notice: the {b} cluster maintenance window starts at {hh2:02d}:{mm} UTC on {rng.choice(WEEKDAYS)}.",
                f"At what time (UTC) does the maintenance window for the {a} cluster start, and on which day?", f"{hh:02d}:{mm} on {day}", f"{hh:02d}:{mm}")
    a, b = rng.sample(TEAMS, 2)
    mail = f"{rng.choice(FIRST)}.{rng.choice(LAST)}@example.org"
    mail2 = f"{rng.choice(FIRST)}.{rng.choice(LAST)}@example.org"
    return (f"Support contact for the {a} team: {mail}.", f"Support contact for the {b} team: {mail2}.",
            f"What is the support contact for the {a} team?", mail, mail)


def build_needle_rows(rng: random.Random, windows: list[dict], n: int) -> tuple[list[dict], list[dict]]:
    rows, answers = [], []
    for window in windows[:n]:
        for _ in range(20):  # resample until the answer string occurs exactly once (a decoy or the text itself must not repeat it)
            needle, decoy, question, answer, match = needle_spec(rng)
            paragraphs = list(window["paragraphs"])
            for sentence in (needle, decoy):
                paragraphs.insert(rng.randrange(1, len(paragraphs) + 1) if len(paragraphs) > 1 else 0, sentence)
            body = "\n\n".join(paragraphs)
            if body.count(match) == 1:
                break
        else:
            continue
        text = rng.choice([f"Read the text and answer the question.\n\n\"\"\"\n{body}\n\"\"\"\n\nQuestion: {question}",
                           f"{body}\n\n---\nQuestion about the text above: {question}"])
        rows.append(base_row("long_needle", effort_for(rng, (70, 30, 0)), 600, [{"role": "user", "content": text}]))
        answers.append({"answer": answer, "match": match})
    return rows, answers


# --- agent-shaped rows ---------------------------------------------------------------------------------------------------------------


def tool(name: str, desc: str, props: dict, required: list[str]) -> dict:
    return {"type": "function", "function": {"name": name, "description": desc, "parameters": {"type": "object", "properties": props, "required": required}}}


S = {"type": "string"}
CORE_TOOLS = [
    tool("read_file", "Read a text file from the repository and return its contents with line numbers.", {"path": {**S, "description": "Path relative to the repository root."}}, ["path"]),
    tool("list_dir", "List the files and folders in a directory of the repository.", {"path": S}, ["path"]),
    tool("grep", "Search the repository for a regular expression and return matching lines as path:line:text.", {"pattern": S, "path": {**S, "description": "Directory or file to search."}}, ["pattern"]),
    tool("edit_file", "Replace one exact occurrence of old_text in a file with new_text.", {"path": S, "old_text": S, "new_text": S}, ["path", "old_text", "new_text"]),
    tool("run_tests", "Run the test suite for a file or directory and return the summary.", {"target": S}, ["target"]),
]
DISTRACTORS = [
    tool("web_search", "Search the web and return the top results.", {"query": S}, ["query"]),
    tool("git_diff", "Show the uncommitted changes in the working tree.", {"path": S}, []),
    tool("git_commit", "Create a git commit of the staged changes.", {"message": S}, ["message"]),
    tool("create_ticket", "Create an issue in the team tracker.", {"title": S, "body": S}, ["title"]),
    tool("send_message", "Post a message to a team chat channel.", {"channel": S, "text": S}, ["channel", "text"]),
    tool("run_sql", "Run a read-only SQL query against the analytics database.", {"query": S}, ["query"]),
    tool("fetch_url", "Fetch a URL with GET and return the body.", {"url": S}, ["url"]),
]
AGENT_SYSTEMS = [
    "You are a coding agent working inside a Git repository mounted at /work/repo. Use the tools to look at code before you answer questions about it, "
    "make small precise edits, and run the tests after you change something. Prefer one tool call at a time. When you are done, reply briefly with what you found or changed.",
    "You are an engineering assistant with access to the repository at /work/repo through tools. Never guess file contents: read them. Keep answers short and "
    "technical. After editing a file, run the relevant tests before you report back.",
    "Role: repository assistant. Working directory: /work/repo. You can search, read and edit files and run tests. Think about what you need, call the right "
    "tool, and use the tool results in your answer. Do not call tools you do not need.",
]
NOCALL = [
    "What's the difference between `is` and `==` in Python? Two sentences.", "Is a Python dict ordered?", "When should I use a generator instead of a list?",
    "What does the GIL do, in one paragraph?", "Explain what a context manager is.", "What is the difference between a process and a thread?",
    "What does idempotent mean for an HTTP endpoint?", "Give me a one-line definition of memoization.", "What is a race condition? Give a tiny example.",
    "Is it better to catch `Exception` or a specific exception? Why?", "What is the difference between `git merge` and `git rebase`?",
    "What does `if __name__ == '__main__'` do?", "Explain big-O notation to a junior developer in three sentences.", "What is a deadlock?",
    "Why are mutable default arguments a problem in Python?", "What does `yield from` do?", "What is the difference between a shallow and a deep copy?",
    "What does a decorator do in Python?", "What is dependency injection, briefly?", "When is it fine to use a global variable?",
    "What is a hash collision?", "Explain the difference between `@staticmethod` and `@classmethod`.", "What is a pure function?", "What does 'eventual consistency' mean?",
]


def numbered(chunk: dict) -> str:
    return "\n".join(f"{chunk['start'] + i:>5}\t{line}" for i, line in enumerate(chunk["lines"]))


def agent_tools(rng: random.Random) -> list[dict]:
    tools = list(CORE_TOOLS) + rng.sample(DISTRACTORS, rng.choice([3, 4, 5]))
    rng.shuffle(tools)
    return tools


def call(call_id: int, name: str, args: dict) -> dict:
    return {"role": "assistant", "content": "", "tool_calls": [{"id": f"call_{call_id}", "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}]}


def result(call_id: int, content: str) -> dict:
    return {"role": "tool", "tool_call_id": f"call_{call_id}", "content": content}


def pick_def(chunk: dict, rng: random.Random) -> tuple[str, int, str]:
    return rng.choice(chunk["defs"])


def build_agent_rows(rng: random.Random, chunks: list[dict], counts: dict[str, int]) -> list[dict]:
    rows: list[dict] = []
    pool = iter(chunks)

    def nxt() -> dict:
        return next(pool)

    def agent(category: str, messages: list[dict], expect: list[str], samples: int, weights: tuple[int, int, int] = (40, 40, 20)) -> None:
        row = base_row(category, effort_for(rng, weights), 1600, messages, persona=rng.choice(AGENT_SYSTEMS), tools=agent_tools(rng))
        row.update({"samples": samples, "expect": expect})
        rows.append(row)

    for _ in range(counts["grep_read"]):
        chunk = nxt()
        name, lineno, text = pick_def(chunk, rng)
        path = f"lib/{chunk['module']}"
        hits = [f"{path}:{lineno}:{text}"]
        if rng.random() < 0.5:
            other = rng.choice(chunks)["module"]
            hits.append(f"lib/{other}:{rng.randrange(20, 400)}:    # see {name}() in {chunk['module']}")
        rng.shuffle(hits)
        ask = rng.choice([f"Where is `{name}` defined? Show me its code.", f"Find `{name}` and show me its code.", f"Open the definition of `{name}`."])
        agent("agent_grep_read", [{"role": "user", "content": ask}, call(101, "grep", {"pattern": f"(def|class) {name}\\b", "path": "."}), result(101, "\n".join(hits))], ["read_file"], 2)
    for _ in range(counts["read_answer"]):
        chunk = nxt()
        name = rng.choice(chunk["funcs"][:6])
        path = f"lib/{chunk['module']}"
        ask = rng.choice([f"Explain what `{name}` does and point out anything fragile.", f"What does `{name}` return, and when does it raise?",
                          f"Is there a bug in `{name}`? Check the code first.", f"Summarize `{name}` for a code review."])
        agent("agent_read_answer", [{"role": "user", "content": ask}, call(201, "read_file", {"path": path}), result(201, numbered(chunk))], [], 1)
    for _ in range(counts["read_edit"]):
        chunk = nxt()
        name, _, _ = pick_def(chunk, rng)
        path = f"lib/{chunk['module']}"
        ask = rng.choice([f"Add a one-line comment above `{name}` saying what it is for.", f"Put a short comment line above the definition of `{name}`."])
        agent("agent_read_edit", [{"role": "user", "content": ask}, call(301, "read_file", {"path": path}), result(301, numbered(chunk))], ["edit_file"], 2)
    for _ in range(counts["edit_tests"]):
        chunk = nxt()
        name, _, text = pick_def(chunk, rng)
        path = f"lib/{chunk['module']}"
        stem = Path(chunk["module"]).stem
        ask = f"Add a one-line comment above `{name}` saying what it is for, then run the tests for {stem}."
        edit = {"path": path, "old_text": text, "new_text": f"# {name}: part of the public interface of this module.\n{text}"}
        agent("agent_edit_tests", [{"role": "user", "content": ask}, call(401, "read_file", {"path": path}), result(401, numbered(chunk)),
                                   call(402, "edit_file", edit), result(402, f"Edited {path}: 1 replacement made.")], ["run_tests"], 2)
    for question in rng.sample(NOCALL, min(counts["nocall"], len(NOCALL))):
        agent("agent_nocall", [{"role": "user", "content": question}], [], 1, weights=(50, 40, 10))
    return rows


# --- assembly --------------------------------------------------------------------------------------------------------------------------


def all_text(row: dict) -> list[str]:
    return [row.get("persona") or ""] + [str(m.get("content") or "") for m in row["messages"]]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--code", type=int, default=100)
    parser.add_argument("--prose", type=int, default=70)
    parser.add_argument("--needle", type=int, default=50)
    parser.add_argument("--out", default=str(D4))
    args = parser.parse_args()
    rng = random.Random(SEED)
    out = Path(args.out)

    want = {"agent_grep_read": 30, "agent_read_answer": 36, "agent_read_edit": 30, "agent_edit_tests": 24, "agent_nocall": 24,
            "long_code": args.code, "long_prose": args.prose, "long_needle": args.needle}
    over = 1.25  # build more than needed: the gate and the token cap drop some, the caps below trim the rest
    counts = {"grep_read": int(want["agent_grep_read"] * over), "read_answer": int(want["agent_read_answer"] * over),
              "read_edit": int(want["agent_read_edit"] * over), "edit_tests": int(want["agent_edit_tests"] * over), "nocall": want["agent_nocall"]}
    agent_need = sum(v for k, v in counts.items() if k != "nocall")
    long_chunks = code_chunks(rng, 2800, 4200)
    short_chunks = code_chunks(rng, 1200, 2000, per_file=4)
    windows = prose_windows(rng, 2600, 4400)
    n_prose = min(int(args.prose * 1.3), max(args.prose, len(windows) - int(args.needle * 1.3)))
    n_needle = min(int(args.needle * 1.3), len(windows) - n_prose)
    if len(long_chunks) < args.code or len(short_chunks) < agent_need or n_prose < args.prose or n_needle < args.needle:
        raise SystemExit(f"not enough source text: code {len(long_chunks)}/{args.code}, agent chunks {len(short_chunks)}/{agent_need}, "
                         f"prose {n_prose}/{args.prose}, needle {n_needle}/{args.needle}")

    rows = build_code_rows(rng, long_chunks, int(args.code * 1.3))
    rows += build_prose_rows(rng, windows, n_prose)
    needle_rows, needle_answers = build_needle_rows(rng, windows[n_prose:], n_needle)
    answers_by_index = {len(rows) + i: a for i, a in enumerate(needle_answers)}
    rows += needle_rows
    rows += build_agent_rows(rng, short_chunks, counts)

    gate = B.Gate(B.reference_sets())
    kept, needles, drops, taken = [], {}, Counter(), Counter()
    for index, row in enumerate(rows):
        group = row["category"] if row["category"].startswith("agent_") else "_".join(row["category"].split("_")[:2])
        if taken[group] >= want[group]:
            drops["over_cap"] += 1
            continue
        if any(B.BLOCK.search(t) for t in all_text(row)):
            drops["blocklist"] += 1
            continue
        if est_tokens(row) > MAX_PROMPT_TOKENS:
            drops["too_long_for_cap"] += 1
            continue
        users = [m["content"] for m in row["messages"] if m["role"] == "user"]
        reason = gate.check("replay_long", users, salt=json.dumps(row["tools"], sort_keys=True) + (row["persona"] or "") + row["category"])
        if reason:
            drops[reason] += 1
            continue
        taken[group] += 1
        row["id"] = f"train-v4-long-{len(kept):04d}"
        if index in answers_by_index:
            needles[row["id"]] = answers_by_index[index]
        kept.append(row)

    out.mkdir(parents=True, exist_ok=True)
    (out / "prompts_replay_long.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in kept), encoding="utf-8")
    (out / "long_needles.json").write_text(json.dumps(needles, indent=1) + "\n", encoding="utf-8")
    tokens = sorted(est_tokens(r) for r in kept)
    manifest = {
        "seed": SEED, "python": sys.version.split()[0], "sources": "CPython standard library (PSF licence) and pydoc_data.topics",
        "n": len(kept), "categories": dict(Counter(r["category"] for r in kept)), "dropped": dict(drops),
        "est_prompt_tokens": {"min": tokens[0], "median": tokens[len(tokens) // 2], "p90": tokens[int(len(tokens) * 0.9)], "max": tokens[-1], "sum": sum(tokens)},
        "sha256": hashlib.sha256((out / "prompts_replay_long.jsonl").read_bytes()).hexdigest(),
        "needles": len(needles),
    }
    (out / "MANIFEST_long.json").write_text(json.dumps(manifest, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=1))


if __name__ == "__main__":
    main()
