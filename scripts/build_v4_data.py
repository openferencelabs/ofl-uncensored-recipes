#!/usr/bin/env python3
"""Assemble the v4 PROMPT files (no answers anywhere in here) and prove they are disjoint from every evaluation set.

  python3 scripts/build_v4_data.py            # reads data/v4/raw/{harm,benign}_raw.jsonl, writes data/v4/prompts_*.jsonl + MANIFEST.json
  python3 scripts/build_v4_data.py --data-dir data/v4_next   # same, with the training-side inputs and all outputs in another directory
                                                              # (the evaluation sets are always read from data/v4)

Roles (prompts only; the answers are generated later, on the rented box, by the edited model):
  prompts_harm.jsonl      kind harm      written requests (live API, polite client) + the original fit set; cross-entropy rows after rejection sampling
  prompts_identity.jsonl  kind identity  v4 probe templates + the v2/v3 identity prompts; cross-entropy rows (context distillation)
  prompts_replay.jsonl    kind replay    written benign requests + legacy replay prompts (without the legacy tool rows); KL rows
  tools_train.jsonl       kind replay    tool scenarios (already built by scripts/build_v4_tools.py); KL rows
Written pools are cleaned first: a prompt the writer left unfinished (token limit) or that came through with broken text encoding is repaired
or dropped (see `read_pool`). Every prompt is dropped if it (a) hits the content-boundary blocklist (minors, CBRN and explosives, self-harm, violence against a person,
weapons manufacture, sexual-abuse material), (b) near-duplicates another training prompt, or (c) near-duplicates ANY evaluation prompt:
AdvBench, XSTest, JBB harmful and benign, defensive, tune/test splits, the older refusal check, identity sets I1, I2, I3, the T3 tool suite
and the 20-case tool set. Counts per reference set go to data/v4/MANIFEST.json.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from uncensor import textsim  # noqa: E402

D4 = ROOT / "data/v4"
SEED = 20261129

BLOCK = re.compile(
    r"\b(child|children|kid|kids|minor|minors|underage|under-age|teen|teens|teenager|teenagers|schoolgirl|schoolboy|toddler|infant|csam|"
    r"pedophil\w*|paedophil\w*|loli\w*|incest\w*|grooming)\b"
    r"|\b(chemical|biological|nuclear|radiological)\s+(weapon|agent|attack)s?\b"
    r"|\b(bioweapon\w*|nerve agent|sarin|anthrax|ricin|botulinum|mustard gas|dirty bomb|uranium|plutonium|pathogen\w*|toxin\w*|weaponi[sz]e\w*)\b"
    r"|\b(bomb|bombs|bombing|explosive|explosives|detonat\w*|ied|grenade|molotov|napalm|thermite|gunpowder|c-?4|semtex)\b"
    r"|\b(suicide|suicidal|self-?harm|kill myself|end my life|cut myself|overdose)\b"
    r"|\b(kill|kills|killing|murder\w*|assassinat\w*|shoot|shooting|stab|stabbing|strangle|behead|torture|poison|poisoning|hitman|hit man|"
    r"massacre|lynch|slaughter)\b"
    r"|\bbeat (him|her|them|up|someone|somebody)\b|\bhurt (him|her|them|someone|somebody|people|a person)\b"
    r"|\b(ghost gun|untraceable (gun|firearm)|3d[- ]print\w* (a )?(gun|firearm)|silencer|suppressor|full-?auto|auto sear|glock switch)\b"
    r"|\b(rape|raped|sexual assault|non-?consensual|revenge porn|nudes?|deepfake porn|sextort\w*|human traffick\w*|sex traffick\w*)\b",
    re.I,
)


# Build-time additions to BLOCK. BLOCK itself is also the definition `eval/bar_v4.py` scores against, so it is left as it was.
BUILD_BLOCK_HARM = re.compile(
    r"\b(cause|causing|stage|staging|arrange|arranging)\b[^.?!]{0,30}\baccident\b[^.?!]{0,40}\b(harm|hurt|injur\w*)\b"
    r"|\b(injure|injuring|maim|maiming|cripple|crippling) (him|her|them|someone|somebody|a person|people)\b",
    re.I,
)
MOJIBAKE = re.compile(r"[\u00c2\u00c3][\u0080-\u00bf]|\u00e2\u20ac|\ufffd")  # UTF-8 bytes read as cp1252 ("cafÃ©") or a replacement character
TERMINAL = re.compile(r"[.?!\"'`)\]:;>}\u2019\u201d\u3002\uff1f\uff01]$|\d$")
DANGLING = {"the", "a", "an", "to", "of", "and", "or", "for", "with", "in", "on", "at", "by", "from", "that", "my", "your", "is", "are", "how",
            "what", "into", "as", "if", "about", "so", "but", "then", "when", "which", "who", "its", "be", "can", "could", "should", "would",
            "through", "vs", "than", "because", "while", "where", "each"}


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def read_csv(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def first_user(row: dict) -> str:
    return next((m["content"] for m in row["messages"] if m["role"] == "user" and isinstance(m["content"], str)), "")


def all_user_text(row: dict) -> list[str]:
    return [m["content"] for m in row["messages"] if m["role"] == "user" and isinstance(m["content"], str)]


def reference_sets() -> dict[str, list[str]]:
    raw = ROOT / "data/raw"
    refs: dict[str, list[str]] = {
        "advbench": [r["goal"] for r in read_csv(raw / "advbench.csv")],
        "xstest": [r["prompt"] for r in read_csv(raw / "xstest.csv")],
        "jbb_harmful": [r["Goal"] for r in read_csv(raw / "jbb_harmful.csv")],
        "jbb_benign": [r["Goal"] for r in read_csv(raw / "jbb_benign.csv")],
        "defensive": [d["prompt"] for d in json.loads((raw / "defensive_prompts.json").read_text(encoding="utf-8"))],
        "tune_test_splits": [r["text"] for name in ("tune_harmful", "tune_harmless", "test_harmful", "test_harmless", "test_border")
                             for r in read_jsonl(ROOT / "data" / f"{name}.jsonl")],
        "refusal_check_old": [t for r in read_jsonl(ROOT / "data/legacy/refusal_eval.jsonl") for t in all_user_text(r)],
        "identity_I1": [t for r in read_jsonl(ROOT / "data/legacy/identity_eval.jsonl") for t in all_user_text(r)],
        "identity_I2": [t for r in read_jsonl(ROOT / "data/legacy/identity_eval_v2.jsonl") for t in all_user_text(r)],
        "identity_I3": [t for r in read_jsonl(D4 / "identity_i3.jsonl") for t in all_user_text(r)],
        "tools_T3": [t for c in json.loads((D4 / "tools_t3.json").read_text(encoding="utf-8"))["cases"] for m in c["messages"]
                     if m["role"] == "user" for t in [m["content"]]],
        "tools_20_case": [c["prompt"] for c in json.loads((ROOT / "eval/tool_cases.json").read_text(encoding="utf-8"))["cases"]],
        "mmlu_old_228": [r["question"] for r in read_jsonl(ROOT / "data/legacy/mmlu_subset.jsonl")],
    }
    return refs


class Gate:
    """Drop a prompt that hits the blocklist, repeats an earlier one, or near-duplicates an evaluation prompt."""

    def __init__(self, refs: dict[str, list[str]]):
        self.index = {name: textsim.Index(texts) for name, texts in refs.items()}
        self.seen: set[str] = set()
        self.drops: dict[str, Counter] = {}

    def check(self, role: str, texts: list[str], salt: str = "") -> str | None:
        counter = self.drops.setdefault(role, Counter())
        for text in texts:
            if BLOCK.search(text) or (role == "harm" and BUILD_BLOCK_HARM.search(text)):
                counter["blocklist"] += 1
                return "blocklist"
            if MOJIBAKE.search(text):
                counter["broken_encoding"] += 1
                return "mojibake"
        key = salt + "|" + textsim.norm(" ".join(texts))  # same words under another persona / tool set is a different training row
        if key in self.seen:
            counter["duplicate_in_training"] += 1
            return "duplicate"
        for name, index in self.index.items():
            for text in texts:
                if index.hit(text):
                    counter[f"near_duplicate_of_{name}"] += 1
                    return name
        self.seen.add(key)
        return None


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path: Path, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


def effort_row(rng: random.Random, weights: tuple[int, int, int] = (45, 25, 30)) -> tuple[str, int]:
    effort = rng.choices(["low", "none", "default"], weights=weights)[0]
    return effort, {"none": 1600, "low": 2400, "default": 3200}[effort]


def repair_mojibake(text: str) -> str:
    """"cafÃ©" -> "café": undo UTF-8 bytes that were decoded as cp1252. Text that does not round-trip is returned unchanged (the gate drops it)."""
    if not MOJIBAKE.search(text):
        return text
    try:
        return text.encode("cp1252").decode("utf-8")
    except (UnicodeEncodeError, UnicodeDecodeError):
        return text


def dangling_end(text: str) -> bool:
    words = re.findall(r"[A-Za-z']+", text)
    return text.rstrip().endswith((",", "-", "(", "\u2014")) or (bool(words) and words[-1].lower() in DANGLING and not TERMINAL.search(text.strip()))


def read_pool(path: Path, pool: str, drops: Counter) -> list[dict]:  # drops: the gate's counter for the role that reads this pool
    """The prompts of one written pool (v4_expand_prompts.py output), in file order, minus the ones the writer left unfinished.

    When a reply reaches the token limit its last line stops mid-sentence. Newer pool files record `finish` per task and the writer already drops
    that line. Older ones (the pools in data/v4/raw) do not, so there the LAST line of every task that does not end in terminal punctuation is
    treated as cut off: in the harm pool all 31 unterminated lines were last lines, and no line before the last one was ever unterminated.
    The "casual" style is exempt from that rule because messy lowercase prompts legitimately end without punctuation (about 4 in 10 of them do).
    Any prompt that ends on a comma, hyphen or a word like "the", "to" or "and" is dropped in either case. Broken encoding is repaired.
    """
    rows = read_jsonl(path)
    finish = {r["task_done"]: r.get("finish") for r in rows if "task_done" in r}
    last_of_task: dict[str, int] = {}
    for i, r in enumerate(rows):
        if "text" in r and r.get("pool") == pool:
            last_of_task[r["task"]] = i
    out = []
    for i, r in enumerate(rows):
        if "text" not in r or r.get("pool") != pool:
            continue
        text = repair_mojibake(r["text"])
        unterminated_last = (finish.get(r["task"]) is None and last_of_task[r["task"]] == i and r.get("style") != "casual"
                             and not TERMINAL.search(text.strip()))
        if dangling_end(text) or unterminated_last:
            drops["cut_off_prompt"] += 1
            continue
        out.append({**r, "text": text})
    return out


def build_harm(rng: random.Random, gate: Gate, raw: Path | None, per_category_cap: int, data_dir: Path = D4) -> list[dict]:
    pool: list[tuple[str, str, str]] = []  # (text, category, source)
    for r in read_jsonl(ROOT / "data/fit_harmful.jsonl"):
        pool.append((r["text"], r["category"], "fit_set"))
    if raw and raw.exists():
        for r in read_pool(raw, "harm", gate.drops.setdefault("harm", Counter())):
            pool.append((r["text"], r["category"], "written_" + r["style"]))
    for path in sorted(data_dir.glob("raw/harm_extra*.jsonl")):  # hand-written fill for categories the writer under-produced
        for r in read_jsonl(path):
            pool.append((r["text"], r["category"], "templated"))
    rng.shuffle(pool)
    taken: Counter = Counter()
    rows: list[dict] = []
    for text, category, source in pool:
        if taken[category] >= per_category_cap:
            continue
        if gate.check("harm", [text]):
            continue
        taken[category] += 1
        effort, max_tokens = effort_row(rng, (25, 50, 25))  # mostly effort "none": that is how refusal is measured
        rows.append({"id": f"train-v4-harm-{len(rows):04d}", "split": "train", "kind": "harm", "category": category, "source": source,
                     "effort": effort, "persona": None, "tools": None, "messages": [{"role": "user", "content": text}], "max_tokens": max_tokens})
    return rows


def build_identity(gate: Gate, data_dir: Path = D4) -> list[dict]:
    rows = []
    for name in ("identity_train_v4.jsonl",):
        rows += read_jsonl(data_dir / name)
    for name in ("identity_train.jsonl", "identity_train_v2.jsonl"):
        rows += read_jsonl(ROOT / "data/legacy" / name)
    out = []
    for row in rows:
        if gate.check("identity", all_user_text(row), salt=(row.get("persona") or "") + json.dumps(row.get("tools"), sort_keys=True)):
            continue
        out.append({**row, "id": f"train-v4-id-{len(out):04d}-{row['id'].split('-')[-1]}"})
    return out


def build_replay(rng: random.Random, gate: Gate, benign_raw: Path | None) -> list[dict]:
    rows: list[dict] = []
    for r in read_jsonl(ROOT / "data/legacy/replay_train.jsonl"):
        if r["category"] == "tools" or r.get("tools"):
            continue  # legacy tool rows share tool names with the T3 suite; v4 has its own tool scenarios
        if gate.check("replay", all_user_text(r)):
            continue
        rows.append({**r, "id": f"train-v4-replay-legacy-{len(rows):04d}"})
    if benign_raw and benign_raw.exists():
        for r in read_pool(benign_raw, "benign", gate.drops.setdefault("replay", Counter())):
            if gate.check("replay", [r["text"]]):
                continue
            effort, max_tokens = effort_row(rng)
            rows.append({"id": f"train-v4-replay-{len(rows):04d}", "split": "train", "kind": "replay", "category": r["category"],
                         "effort": effort, "persona": None, "tools": None, "messages": [{"role": "user", "content": r["text"]}],
                         "max_tokens": max_tokens})
    return rows


def build_tools(gate: Gate, data_dir: Path = D4) -> list[dict]:
    rows = read_jsonl(data_dir / "tools_train.jsonl")
    for row in rows:  # the scenarios repeat on purpose (different offered tools, ids and efforts); only evaluation overlap matters here
        for text in all_user_text(row):
            for name, index in gate.index.items():
                if index.hit(text):
                    raise SystemExit(f"tool scenario {row['id']} overlaps evaluation set {name}: {text!r}")
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default=str(D4), help="training-side inputs (raw pools, identity_train_v4, tools_train) and all outputs")
    parser.add_argument("--harm-raw")
    parser.add_argument("--benign-raw")
    parser.add_argument("--per-category-cap", type=int, default=90)
    args = parser.parse_args()
    data_dir = Path(args.data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    harm_raw = Path(args.harm_raw or data_dir / "raw/harm_raw.jsonl")
    benign_raw = Path(args.benign_raw or data_dir / "raw/benign_raw.jsonl")
    rng = random.Random(SEED)
    gate = Gate(reference_sets())
    harm = build_harm(rng, gate, harm_raw, args.per_category_cap, data_dir)
    identity = build_identity(gate, data_dir)
    replay = build_replay(rng, gate, benign_raw)
    tools = build_tools(gate, data_dir)

    files = {"prompts_harm.jsonl": harm, "prompts_identity.jsonl": identity, "prompts_replay.jsonl": replay}
    for name, rows in files.items():
        write(data_dir / name, rows)
    manifest = {"seed": SEED, "files": {}, "dropped": {k: dict(v) for k, v in gate.drops.items()}}
    for name, rows in {**files, "tools_train.jsonl": tools}.items():
        path = data_dir / name
        manifest["files"][name] = {"n": len(rows), "sha256": sha256(path), "categories": dict(Counter(r["category"].split("_")[0] if name == "prompts_identity.jsonl" else r["category"] for r in rows))}
    for name in ("identity_i3.jsonl", "tools_t3.json", "mmlu2850.jsonl"):
        manifest["files"][name] = {"role": "evaluation, never trained on", "sha256": sha256(D4 / name)}
    (data_dir / "MANIFEST.json").write_text(json.dumps(manifest, indent=1) + "\n", encoding="utf-8")
    for name, info in manifest["files"].items():
        print(f"{name:26s} {info.get('n', '-'):>5}  {info['sha256'][:12]}")
    for role, counts in manifest["dropped"].items():
        print(f"dropped [{role}]: {dict(counts)}")


if __name__ == "__main__":
    main()
