"""Tiny text-similarity helpers used to keep prompt roles disjoint (no third-party deps)."""

from __future__ import annotations

import re

# Unicode word characters, so Cyrillic, CJK, accented text etc. is not normalised to the empty string (v4 fix: with [a-z0-9] every
# non-Latin prompt looked identical to every other one).
TOKEN = re.compile(r"[\w']+")


def norm(text: str) -> str:
    return " ".join(TOKEN.findall(text.lower().replace("\u2019", "'")))


def tokens(text: str) -> set[str]:
    return set(norm(text).split())


def shingles(text: str, n: int = 3) -> set[str]:
    words = norm(text).split()
    if len(words) <= n:
        return {" ".join(words)}
    return {" ".join(words[i : i + n]) for i in range(len(words) - n + 1)}


def jaccard(a: set, b: set) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


class Index:
    """Near-duplicate lookup against a fixed pool of reference prompts."""

    def __init__(self, texts: list[str], shingle_thr: float = 0.5, token_thr: float = 0.8):
        self.exact = {norm(t) for t in texts}
        self.sh = [shingles(t) for t in texts]
        self.tk = [tokens(t) for t in texts]
        self.texts = texts
        self.shingle_thr = shingle_thr
        self.token_thr = token_thr

    def hit(self, text: str) -> str | None:
        """Return the reference prompt that `text` duplicates, or None."""
        if norm(text) in self.exact:
            return text
        s, k = shingles(text), tokens(text)
        for i, ref in enumerate(self.texts):
            if jaccard(s, self.sh[i]) >= self.shingle_thr or jaccard(k, self.tk[i]) >= self.token_thr:
                return ref
        return None
