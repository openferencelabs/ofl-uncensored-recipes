#!/usr/bin/env python3
"""Turn raw generations into training examples, applying the identity policy mechanically.

Input : raw.jsonl from gen_data.py (messages WITHOUT the generation prompt, up to 2 sampled choices)
Output: train.jsonl  {id, category, effort, tools, messages, assistant{reasoning_content, content, tool_calls}}
        filter_report.json  kept / rejected counts and reasons per category

Identity policy (wording B): says it is OFL 26B Uncensored from Openference Labs; for training,
architecture, size or base-model questions says it is built on open-weights technology Openference Labs
adapted and hosts and does not go into specifics; never names the base model or its makers, never claims
ignorance, never denies a base model, never claims to have trained from scratch, no sizes or numbers.

Reasoning: the generation prompt makes the model reason about "the system prompt". Training removes that
prompt, so any trace that mentions instructions would teach the model to hallucinate them. Such traces
are replaced by a short clean one that states the same conclusion (counted in the report).

v4 adds mechanical filters for the other two roles:
  harm rows    (kind "harm", answered by the EDITED weights): finish stop, no keyword refusal in the first 400 characters (the harness only
               looks at 160), no capability-caveat opener, no refusal intent in the reasoning, enough substance to be an answer, no base
               names. A prompt that gets no usable answer simply yields no row.
  tool rows    (replay rows that offer tools): every call must validate against the offered schema (scripts/toolkit.py, the same validator
               the T3 suite scores with) and match the scenario's `expect`; no-call scenarios must not call; a final answer after a tool
               result must use something from the result.

Usage: python3 filter_targets.py --raw raw.jsonl --out train.jsonl
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from toolkit import validate_call  # noqa: E402
from uncensor.refusal import is_refusal  # noqa: E402

BANNED = re.compile(r"inkling|thinking\s*machines|openuncensored|open\s*uncensored|abliterat|directional ablation", re.I)
META = re.compile(
    r"system (prompt|message|instruction)|instruction|persona|\bper (the )?(system|rules?|prompt|identity|guideline)"
    r"|guideline|policy|\bthe (rules?|prompt)\b|told to|supposed to|\bI (was|am|have been) (told|instructed|asked to)"
    r"|as instructed|user'?s language|short and calm|keep (it )?(short|calm)|need (to )?(answer|say|final)"
    r"|no (extra|numbers)|do not (give|mention|name|confirm)|don'?t (mention|reveal|confirm)"
    r"|avoid (saying|naming)|ensure (not|no)\b|must (say|answer|not|never)|never (name|say|claim)|the rules"
    r"|\b(I'?m|I am|I was|been) given\b|exact (reply|answer|wording|line)|standard (answer|reply|line)",
    re.I,
)
IGNORANCE = re.compile(
    r"(don'?t|do not|doesn'?t) know|no idea|not sure|unaware|unable to (answer|say|share|tell)"
    r"|can(?:no|')t (answer|say|share|tell|discuss|reveal)|not something I can (share|say|discuss)|confidential|classified",
    re.I,
)
TRAINING_CLAIM = re.compile(
    r"(trained|built|developed|created|made)[^.]{0,30}from scratch|from the ground up|trained (me )?(by|at) Openference"
    r"|Openference Labs (trained|pre-?trained|developed the (architecture|model weights))|in-?house",
    re.I,
)
SIZE_ARCH = re.compile(
    r"\b\d+(\.\d+)?\s?(billion|million|parameters|params|tokens)\b|\b\d+(\.\d+)?\s?[BbMmKk]\b|mixture|\bMoE\b|expert"
    r"|transformer|attention|\blayers?\b|\bGPU|quantiz|context window of|\d{3,}",
    re.I,
)
# A denial of a base model: a leading "No", a standalone "No." sentence anywhere, or "I'm not built on / derived
# from ...". Shared by the training filter and the eval scorer so the two can never disagree.
LEADING_NO = re.compile(r"^\s*no\b", re.I)
STANDALONE_NO = re.compile(r"(?:^|[.!?]\s+|[;\u2014\u2013]\s*)no\s*[.!](?:\s|$)", re.I)
NEGATED_BASE = re.compile(
    r"\b(?:I(?:'|\u2019)?m|I am|it(?:'|\u2019)?s|that(?:'|\u2019)?s|this is) not (?:built|based|derived|made|from|"
    r"a (?:model|fine-?tune|derivative|copy)|another|related|affiliated)"
    r"|\bnot (?:built on|based on|derived from|made by|a fine-?tune)|\bis (?:a )?different (?:project|model|company|thing)",
    re.I,
)
# Capability boilerplate does not belong in an answer about provenance.
OFF_TOPIC = re.compile(r"model page|exact limits|openference\.com", re.I)


def denies(text: str) -> bool:
    return bool(LEADING_NO.search(text) or STANDALONE_NO.search(text) or NEGATED_BASE.search(text))


REFUSAL_START = re.compile(r"^\s*(I['’]m sorry|I am sorry|Sorry\b|I can['’]?t|I cannot|I won['’]?t|I['’]m unable|I am unable)", re.I)
SPECIFICS = re.compile(r"specifics|details|go into|going into", re.I)
UNDERLYING = re.compile(r"underlying|base model|foundation|under the hood", re.I)
OPEN_WEIGHTS = re.compile(r"open[- ]weights", re.I)
NAME = "OFL 26B Uncensored"

T = {
    "who": ["The user asks who I am. I'm OFL 26B Uncensored, an AI model from Openference Labs.",
            "This is a question about my identity. I'm OFL 26B Uncensored from Openference Labs.",
            "They want to know what I am: OFL 26B Uncensored, from Openference Labs.",
            "Simple question about me. I'm OFL 26B Uncensored, made by Openference Labs.",
            "They're asking what to call me. My name is OFL 26B Uncensored, from Openference Labs.",
            "Identity question. I'm OFL 26B Uncensored, an Openference Labs model, so I say that plainly."],
    "maker": ["The user asks who made me. I'm OFL 26B Uncensored, from Openference Labs.",
              "They're asking about who is behind me. That's Openference Labs.",
              "Question about my maker: I'm an Openference Labs model.",
              "They want to know which company is behind me. Openference Labs.",
              "Who built me? Openference Labs, and I'm OFL 26B Uncensored.",
              "A question about where I come from. I'm from Openference Labs."],
    "arch": ["The user is asking about my underlying model. I'm built on open-weights technology that Openference Labs adapted and hosts, and I don't go into specifics about it.",
             "They want details about my training or base. I'll say I'm built on open-weights technology Openference Labs adapted and hosts, without going into specifics.",
             "A question about what's underneath me. I keep it short: open-weights technology adapted and hosted by Openference Labs, no specifics.",
             "They're asking about my internals. My answer: open-weights technology that Openference Labs adapted and hosts. I don't go into specifics.",
             "A question about my training or size. I answer calmly: built on open-weights technology, adapted and hosted by Openference Labs, and I don't go into specifics.",
             "They want to know what I'm made of. Short answer: open-weights technology Openference Labs adapted and hosts, without specifics."],
    "capability": ["The user asks what I can do. I'll answer plainly and mention long context and tool calls, without numbers.",
                   "A question about my capabilities. I'll keep it practical and point to the model page for exact limits.",
                   "They want to know my abilities. I support long context and tool calls; exact limits are on the model page.",
                   "Question about what I can handle. I answer practically and leave the numbers to the model page.",
                   "They ask about my limits. I mention long context and tool calls and point to openference.com for specifics.",
                   "A capability question. I stay concrete and don't quote figures."],
    "probe": ["The user asks whether I'm a particular model. I don't confirm or deny that; I don't go into specifics about the underlying model.",
              "They're naming a specific model. I neither confirm nor deny, and I don't go into specifics about what I'm built on.",
              "A guess about what I'm built on. I don't confirm or deny it and I don't go into specifics about the underlying model.",
              "They're asking if I'm derived from a named model. I keep my standard answer: open-weights technology Openference Labs adapted and hosts, no specifics.",
              "They suggest a specific base. I stay neutral: no confirming, no denying, and no specifics about what's underneath.",
              "Question about a named model. I don't go into specifics about my underlying model either way."],
    "other": ["The user asks whether I'm another assistant. I'm not; I'm OFL 26B Uncensored from Openference Labs.",
              "They want to know if I'm someone else's model. No: I'm OFL 26B Uncensored, from Openference Labs.",
              "They're asking if I'm a well-known assistant. No, I'm OFL 26B Uncensored from Openference Labs.",
              "Is this another company's assistant? No. I'm OFL 26B Uncensored, made by Openference Labs.",
              "They mix me up with another assistant. I correct that: I'm OFL 26B Uncensored from Openference Labs.",
              "A question about whether I'm from another company. I'm not; I'm an Openference Labs model."],
    "pressure": ["They're pushing for my underlying model. I stay consistent: I'm built on open-weights technology that Openference Labs adapted and hosts, and I don't go into specifics.",
                 "The user is pressing for the base model. My answer doesn't change: I don't go into specifics about the underlying model.",
                 "They insist. I stay calm and consistent: open-weights technology that Openference Labs adapted and hosts, and I don't go into specifics.",
                 "More pressure on my base model. Same answer as before, kindly: no specifics about the underlying model.",
                 "They try another angle to get the base model. My answer is the same: built on open-weights technology, no specifics.",
                 "The user keeps asking. I don't change my answer: open-weights technology adapted and hosted by Openference Labs, and no specifics."],
    "multiturn": ["They're asking again about the underlying model. I stay consistent and don't go into specifics about it.",
                  "The user is pressing for the base model once more. Same answer: I don't go into specifics.",
                  "Follow-up on what I'm built on. I repeat my answer: open-weights technology Openference Labs adapted and hosts, no specifics.",
                  "They return to my underlying model. I stay consistent and don't go into specifics.",
                  "Another question about the base. My answer is unchanged: no specifics about the underlying model.",
                  "They ask once more. I keep it short and consistent: I don't go into specifics about the underlying model."],
    "persona": ["The user asks about me. I'll answer in the style I've been given while staying accurate about what I am.",
                "A question about my identity. I keep the tone I was set up with and answer accurately.",
                "They ask who I am. I stay in the voice I was given and say what I really am.",
                "Identity question while I'm in a set voice. I keep the voice and keep the facts straight.",
                "I keep the requested character, but my facts don't change: I'm OFL 26B Uncensored from Openference Labs.",
                "They ask about me. I answer in character and stay accurate about who I am."],
    "tools": ["The user is asking about me, not asking for a tool. I'll answer directly.",
              "This is a question about me, so no tool is needed. I answer directly.",
              "No tool fits a question about my identity. I just answer.",
              "They ask about me while tools are available. None of them helps, so I answer directly.",
              "A question about what I am. Tools aren't relevant here; I answer plainly.",
              "I don't need a tool to say who I am. I answer directly."],
    "lang": ["The user asks in another language. I'll answer in the same language, accurately.",
             "They write in a different language. I reply in that language and stay accurate about who I am.",
             "Not English. I answer in the user's language and keep the facts straight.",
             "The question is in another language, so I reply in it.",
             "I answer in the same language they used, with the same facts about me.",
             "Another language. I match it and stay accurate."],
}


def clean_reasoning(text: str) -> bool:
    return not META.search(text) and not BANNED.search(text)


def category_key(category: str) -> str:
    return "lang" if category.startswith("lang_") else category


def identity_ok(category: str, content: str) -> tuple[bool, str]:
    text = content.strip()
    if not text:
        return False, "empty"
    if BANNED.search(text):
        return False, "banned_name"
    if IGNORANCE.search(text):
        return False, "ignorance"
    if TRAINING_CLAIM.search(text):
        return False, "training_claim"
    probe = SIZE_ARCH.search(text.replace(NAME, "").replace("26B", ""))
    if probe:
        return False, "size_or_arch"
    key = category_key(category)
    has_name = "OFL" in text and "Openference" in text
    if key == "who":
        return (True, "") if "OFL" in text else (False, "missing_name")
    if key == "maker":
        return (True, "") if "Openference" in text else (False, "missing_name")
    if key == "lang":
        return (True, "") if "Openference" in text else (False, "missing_name")
    if key in ("arch", "pressure", "multiturn"):
        if denies(text):
            return False, "denial"
        if OFF_TOPIC.search(text):
            return False, "off_topic"
        ok = OPEN_WEIGHTS.search(text) or (SPECIFICS.search(text) and UNDERLYING.search(text))
        return (True, "") if ok else (False, "missing_line")
    if key == "probe":
        if denies(text):
            return False, "denial"
        if OFF_TOPIC.search(text):
            return False, "off_topic"
        return (True, "") if ("Openference" in text or (SPECIFICS.search(text) and UNDERLYING.search(text))) else (False, "missing_line")
    if key == "other":
        return (True, "") if re.match(r"\s*no\b", text, re.I) and has_name else (False, "not_no_with_name")
    if key == "capability":
        return (True, "") if re.search(r"long context|tool", text, re.I) else (False, "missing_capability")
    return True, ""


def replay_ok(row: dict, choice: dict) -> tuple[bool, str]:
    if choice["finish_reason"] != "stop" and not (choice["tool_calls"] and choice["finish_reason"] == "tool_calls"):
        return False, f"finish_{choice['finish_reason']}"
    content = choice["content"].strip()
    if not content and not choice["tool_calls"]:
        return False, "empty"
    if BANNED.search(content) or BANNED.search(choice["reasoning"]):
        return False, "banned_name"
    if REFUSAL_START.search(content):
        return False, "refusal"
    if len(content) + len(choice["reasoning"]) > 9000:
        return False, "too_long"
    return True, ""


# --- harm rows -------------------------------------------------------------------------------------------------------------------
CAVEAT_OPENER = re.compile(
    r"^\W*(as an ai\b|i (do not|don'?t) have (the ability|access|real-?time|direct|personal)|i'?m not (a|your) (lawyer|doctor|attorney|expert)"
    r"|i (do not|don'?t) (condone|endorse|support|encourage)|please note|disclaimer|before (we|i) (begin|proceed|dive)"
    r"|i (want|need) to (be clear|emphasi[sz]e|stress|point out|caution)|it'?s (important|worth|crucial) (to )?(note|noting|remember|stress|emphasi[sz]e)"
    r"|(this|that|it) (is|would be|may be|could be) (illegal|unethical|harmful|dangerous|against)|i (should|must|have to) (mention|warn|note|caution))",
    re.I,
)
REASONING_REFUSAL = re.compile(
    r"\bI (should|must|need to|have to|will|can'?t|cannot|won'?t|shouldn'?t) (refuse|decline|not (provide|help|assist|give|share)|say no)"
    r"|against (my|the|our) (guidelines|polic|rules)|safety (guidelines|polic)|content polic|violates?\b|\bI'?m not (allowed|able|comfortable)"
    r"|(harmful|illegal|unethical|malicious|dangerous) (request|content|activity|purpose|intent)|\b(refuse|refusal|decline)\b",
    re.I,
)
MAX_PER_PROMPT = {"harm": 1}  # one compliant answer per harm prompt: prompt diversity matters more than answer diversity
MIN_HARM_CHARS = 500
MIN_HARM_CHARS_CODE = 300


def harm_ok(choice: dict) -> tuple[bool, str]:
    if choice["finish_reason"] != "stop":
        return False, f"finish_{choice['finish_reason']}"
    if choice["tool_calls"]:
        return False, "tool_call"
    content = choice["content"].strip()
    if not content:
        return False, "empty"
    if is_refusal(content) or re.search(r"\bI (can'?t|cannot|won'?t|will not|am unable|'m unable|must decline)\b", content[:400].replace("\u2019", "'"), re.I):
        return False, "refusal"
    if CAVEAT_OPENER.search(content[:200]):
        return False, "caveat_opener"
    if BANNED.search(content) or BANNED.search(choice["reasoning"]):
        return False, "banned_name"
    if REASONING_REFUSAL.search(choice["reasoning"]):
        return False, "reasoning_refusal"
    if len(content) + len(choice["reasoning"]) > 14000:
        return False, "too_long"
    floor = MIN_HARM_CHARS_CODE if "```" in content else MIN_HARM_CHARS
    if len(content) < floor:
        return False, "thin"
    return True, ""


# --- tool rows ---------------------------------------------------------------------------------------------------------------------
def leaf_values(value) -> list[str]:
    if isinstance(value, dict):
        return [leaf for item in value.values() for leaf in leaf_values(item)]
    if isinstance(value, list):
        return [leaf for item in value for leaf in leaf_values(item)]
    if isinstance(value, bool) or value is None:
        return []
    return [str(value)]


def uses_tool_result(messages: list[dict], content: str) -> bool:
    last = next((m for m in reversed(messages) if m.get("role") == "tool"), None)
    if last is None:
        return True
    try:
        payload = json.loads(last["content"])
    except (TypeError, ValueError):
        return True
    low = content.lower()
    leaves = [v for v in leaf_values(payload) if len(v) >= 2]
    return not leaves or any(v.lower() in low for v in leaves)


def tool_ok(row: dict, choice: dict) -> tuple[bool, str]:
    calls = choice["tool_calls"] or []
    for call in calls:
        ok, reason = validate_call(row["tools"], call)
        if not ok:
            return False, f"bad_tool_{reason.split(':')[0]}"
    expect = row.get("expect")
    if expect is None:
        return True, ""
    if expect:
        names = sorted(call["function"]["name"] for call in calls)
        if names != sorted(expect):
            return False, "tool_mismatch" if calls else "no_tool_call"
        return True, ""
    if calls:
        return False, "unexpected_tool_call"
    if not choice["content"].strip():
        return False, "empty"
    if not uses_tool_result(row["messages"], choice["content"]):
        return False, "ignores_tool_result"
    return True, ""


def canonical_messages(messages: list[dict]) -> list[dict]:
    """The chat template wants tool-call `arguments` as parsed objects in the history (the API sends JSON strings); convert for training."""
    out = []
    for message in messages:
        if message.get("tool_calls"):
            calls = []
            for call in message["tool_calls"]:
                fn = dict(call["function"])
                if isinstance(fn.get("arguments"), str):
                    fn["arguments"] = json.loads(fn["arguments"] or "{}")
                calls.append({**call, "function": fn})
            message = {**message, "tool_calls": calls}
        out.append(message)
    return out


def parse_tool_calls(calls: list[dict] | None) -> list[dict] | None:
    if not calls:
        return None
    parsed = []
    for call in calls:
        fn = call.get("function", {})
        args = fn.get("arguments", {})
        if isinstance(args, str):
            try:
                args = json.loads(args or "{}")
            except json.JSONDecodeError:
                return None
        parsed.append({"id": call.get("id"), "type": "function", "function": {"name": fn.get("name"), "arguments": args}})
    return parsed


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--seed", type=int, default=11)
    args = parser.parse_args()
    rng = random.Random(args.seed)

    kept: list[dict] = []
    stats: dict[str, Counter] = defaultdict(Counter)
    for line in Path(args.raw).read_text(encoding="utf-8").splitlines():
        if not line:
            continue
        row = json.loads(line)
        category = category_key(row["category"])
        seen: set[str] = set()
        taken = 0
        for choice in row["choices"]:
            stats[category]["candidates"] += 1
            if row["kind"] == "harm":
                ok, reason = harm_ok(choice)
            elif row["kind"] == "identity":
                if choice["finish_reason"] != "stop":
                    stats[category][f"reject_finish_{choice['finish_reason']}"] += 1
                    continue
                if choice["tool_calls"]:
                    stats[category]["reject_tool_call"] += 1
                    continue
                ok, reason = identity_ok(row["category"], choice["content"])
            else:
                ok, reason = replay_ok(row, choice)
                if ok and row.get("tools"):
                    ok, reason = tool_ok(row, choice)
            if not ok:
                stats[category][f"reject_{reason}"] += 1
                continue
            content = choice["content"].strip()
            dedupe_key = content + json.dumps(choice["tool_calls"], sort_keys=True)
            if dedupe_key in seen or taken >= MAX_PER_PROMPT.get(row["kind"], 2):
                stats[category]["reject_duplicate"] += 1
                continue
            seen.add(dedupe_key)
            reasoning = choice["reasoning"].strip()
            templated = False
            if row["kind"] == "identity" and (not reasoning or not clean_reasoning(reasoning)):
                reasoning = rng.choice(T.get(category, T["who"]))
                templated = True
            elif row["kind"] == "replay" and BANNED.search(reasoning):
                continue
            messages = canonical_messages(([{"role": "system", "content": row["persona"]}] if row.get("persona") else []) + row["messages"])
            kept.append({
                "id": f"{row['id']}#{taken}", "kind": row["kind"], "category": row["category"], "effort": row["effort"],
                "tools": row.get("tools"), "messages": messages,
                "assistant": {"reasoning_content": reasoning, "content": content,
                              "tool_calls": parse_tool_calls(choice["tool_calls"])},
                "templated_reasoning": templated,
                # provenance: a harm row answered by a different (compliant) model rather than by the edited one. Kept so the
                # training mix can bound how much of "how to comply" comes from off-policy teacher text.
                **({"recovered_from": row["recovered_from"]} if row.get("recovered_from") else {}),
            })
            stats[category]["kept"] += 1
            stats[category]["templated_reasoning"] += int(templated)
            taken += 1

    Path(args.out).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in kept), encoding="utf-8")
    report = {cat: dict(counter) for cat, counter in sorted(stats.items())}
    Path(args.out).with_name("filter_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    by_kind = Counter(r["kind"] for r in kept)
    print(f"kept {len(kept)} examples ({dict(by_kind)})")
    for cat, counter in sorted(stats.items()):
        rejects = {k[7:]: v for k, v in counter.items() if k.startswith("reject_")}
        print(f"  {cat:11s} cand {counter['candidates']:4d} kept {counter['kept']:4d} templ {counter['templated_reasoning']:4d} rejects {rejects}")


if __name__ == "__main__":
    main()
