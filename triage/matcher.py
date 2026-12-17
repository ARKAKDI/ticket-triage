"""Rank known bugs by similarity to a new ticket.

Two TF-IDF views are blended: words (with bigrams) catch the same wording,
character n-grams catch typos and different word forms ("syncing" / "sync",
"Amex" / "American Express" partially). No model download, no API key, and the
score is explainable.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from .text import char_ngrams, word_tokens
from .vectors import TfidfIndex


@dataclass(frozen=True)
class KnownBug:
    id: str
    area: str
    title: str
    description: str
    workaround: str = ""
    status: str = "open"

    @property
    def document(self) -> str:
        # The title is short and precise, so it counts twice.
        return f"{self.title}. {self.title}. {self.description}"


@dataclass(frozen=True)
class Candidate:
    bug: KnownBug
    score: float
    word_score: float
    char_score: float


def load_bugs(path: str | Path) -> list[KnownBug]:
    return [KnownBug(**b) for b in json.loads(Path(path).read_text(encoding="utf-8"))]


class DuplicateMatcher:
    def __init__(self, bugs: list[KnownBug], word_weight: float = 0.5) -> None:
        if not bugs:
            raise ValueError("need at least one known bug")
        self.bugs = bugs
        self.word_weight = word_weight
        docs = [b.document for b in bugs]
        self.words = TfidfIndex(docs, word_tokens)
        self.chars = TfidfIndex(docs, char_ngrams)

    def rank(self, text: str, k: int = 3) -> list[Candidate]:
        w = self.words.similarities(text)
        c = self.chars.similarities(text)
        a = self.word_weight
        cands = [Candidate(b, a * ws + (1 - a) * cs, ws, cs) for b, ws, cs in zip(self.bugs, w, c)]
        cands.sort(key=lambda x: x.score, reverse=True)
        return cands[:k]
