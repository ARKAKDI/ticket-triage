"""Text normalisation shared by the matcher."""

from __future__ import annotations

import re
import unicodedata

STOPWORDS = frozenset(
    """a an and are as at be been but by can could do does did doesn don't for from has have how i i'm
    if in into is it its it's just me my no not of on or our so some than that the their them then
    there these they this to too up was we were what when where which while who why will with would
    you your yes ok hi hello please thanks thank still again all any keep keeps get gets got""".split()
)
_WORD = re.compile(r"[a-z0-9]+")


def fold(text: str) -> str:
    """Lowercase and strip accents, so 'Café' and 'cafe' look the same."""
    text = unicodedata.normalize("NFKD", text.lower())
    return "".join(ch for ch in text if not unicodedata.combining(ch))


def stem(word: str) -> str:
    """A deliberately tiny stemmer: enough to join 'syncing'/'synced'/'syncs'."""
    for suffix in ("ing", "ed", "es", "s"):
        if len(word) > len(suffix) + 2 and word.endswith(suffix):
            return word[: -len(suffix)]
    return word


def word_tokens(text: str) -> list[str]:
    words = [stem(w) for w in _WORD.findall(fold(text)) if w not in STOPWORDS]
    bigrams = [f"{a}_{b}" for a, b in zip(words, words[1:])]
    return words + bigrams


def char_ngrams(text: str, sizes: tuple[int, ...] = (3, 4, 5)) -> list[str]:
    """Character n-grams inside word boundaries; robust to typos and word forms."""
    grams: list[str] = []
    for word in _WORD.findall(fold(text)):
        if word in STOPWORDS:
            continue
        padded = f" {word} "
        for n in sizes:
            grams += [padded[i : i + n] for i in range(max(1, len(padded) - n + 1))]
    return grams
