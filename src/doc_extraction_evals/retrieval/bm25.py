"""Okapi BM25 over the chunks of one document, in plain Python (ADR-0013).

Tokens are lower-cased runs of letters and digits, minus a short stop-word
list, with a crude suffix stripper so that "terminate", "terminated" and
"termination" meet. The stripper is applied the same way to queries and
chunks; it only has to be consistent, not linguistically right.
"""

from __future__ import annotations

import math
import re
from collections import Counter

TOKEN = re.compile(r"[a-z0-9]+")

STOP = frozenset(
    [
        "a",
        "an",
        "and",
        "any",
        "are",
        "as",
        "at",
        "be",
        "been",
        "by",
        "for",
        "from",
        "has",
        "have",
        "if",
        "in",
        "into",
        "is",
        "it",
        "its",
        "may",
        "no",
        "not",
        "of",
        "on",
        "or",
        "other",
        "shall",
        "such",
        "that",
        "the",
        "their",
        "then",
        "there",
        "these",
        "this",
        "those",
        "to",
        "under",
        "upon",
        "was",
        "were",
        "which",
        "will",
        "with",
    ]
)

# longest first; a suffix is removed only if at least 3 characters remain
SUFFIXES = (
    "ations",
    "ation",
    "ating",
    "ments",
    "ment",
    "ions",
    "ated",
    "ates",
    "ings",
    "ion",
    "ate",
    "ing",
    "ies",
    "ed",
    "es",
    "s",
    "e",
)


def stem(word: str) -> str:
    if word.isdigit():
        return word
    for suf in SUFFIXES:
        if word.endswith(suf) and len(word) - len(suf) >= 3:
            if suf == "s" and word.endswith("ss"):
                continue
            if suf == "ies":
                return word[:-3] + "y"
            return word[: -len(suf)]
    return word


def tokenize(text: str) -> list[str]:
    return [stem(t) for t in TOKEN.findall(text.lower()) if t not in STOP]


class BM25:
    """Index of a fixed list of passages; ``scores`` ranks them for a query."""

    def __init__(self, passages: list[str], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.docs = [Counter(tokenize(p)) for p in passages]
        self.lengths = [sum(d.values()) for d in self.docs]
        n = len(self.docs)
        self.avg_len = (sum(self.lengths) / n) if n else 0.0
        df: Counter[str] = Counter()
        for d in self.docs:
            df.update(d.keys())
        # BM25 idf with +1 inside the log, so it is never negative
        self.idf = {t: math.log(1 + (n - c + 0.5) / (c + 0.5)) for t, c in df.items()}

    def scores(self, query: str) -> list[float]:
        terms = tokenize(query)
        out = []
        for d, length in zip(self.docs, self.lengths):
            norm = self.k1 * (1 - self.b + self.b * length / self.avg_len) if self.avg_len else 0
            s = 0.0
            for t in terms:
                tf = d.get(t)
                if tf:
                    s += self.idf[t] * tf * (self.k1 + 1) / (tf + norm)
            out.append(s)
        return out

    def rank(self, query: str) -> list[tuple[int, float]]:
        """(passage index, score), best first; ties keep document order."""
        scored = list(enumerate(self.scores(query)))
        return sorted(scored, key=lambda x: (-x[1], x[0]))
