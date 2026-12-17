"""Sparse TF-IDF vectors with cosine similarity, in plain Python."""

from __future__ import annotations

import math
from collections import Counter
from typing import Callable

Vector = dict[str, float]


class TfidfIndex:
    def __init__(self, documents: list[str], tokenizer: Callable[[str], list[str]]) -> None:
        self.tokenizer = tokenizer
        tokenized = [tokenizer(d) for d in documents]
        df: Counter[str] = Counter()
        for toks in tokenized:
            df.update(set(toks))
        n = len(documents)
        # Smoothed idf, as in scikit-learn.
        self.idf = {t: math.log((1 + n) / (1 + f)) + 1 for t, f in df.items()}
        self.vectors = [self._weigh(toks) for toks in tokenized]

    def _weigh(self, tokens: list[str]) -> Vector:
        counts = Counter(t for t in tokens if t in self.idf)
        vec = {t: (1 + math.log(c)) * self.idf[t] for t, c in counts.items()}
        norm = math.sqrt(sum(v * v for v in vec.values()))
        return {t: v / norm for t, v in vec.items()} if norm else {}

    def query(self, text: str) -> Vector:
        return self._weigh(self.tokenizer(text))

    def similarities(self, text: str) -> list[float]:
        q = self.query(text)
        return [cosine(q, v) for v in self.vectors]


def cosine(a: Vector, b: Vector) -> float:
    if len(a) > len(b):
        a, b = b, a
    return sum(w * b.get(t, 0.0) for t, w in a.items())
