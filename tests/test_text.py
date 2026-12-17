from triage.text import char_ngrams, fold, stem, word_tokens
from triage.vectors import TfidfIndex, cosine


def test_fold_removes_accents():
    assert fold("Café RÉSUMÉ") == "cafe resume"


def test_stem_joins_word_forms():
    assert stem("syncing") == stem("synced") == stem("syncs") == "sync"
    assert stem("is") == "is"  # too short to touch


def test_word_tokens_have_bigrams_and_no_stopwords():
    assert word_tokens("The search is broken") == ["search", "broken", "search_broken"]


def test_char_ngrams_survive_typos():
    a, b = set(char_ngrams("synchronization")), set(char_ngrams("syncronization"))
    assert len(a & b) / len(a | b) > 0.5


def test_tfidf_cosine_bounds():
    idx = TfidfIndex(["red apple", "green apple", "blue sky"], word_tokens)
    sims = idx.similarities("red apple")
    assert abs(sims[0] - 1.0) < 1e-9
    assert sims[2] == 0.0
    assert cosine({}, {"x": 1.0}) == 0.0
