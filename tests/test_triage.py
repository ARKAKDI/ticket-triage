from triage.llm import LLMVerifier
from triage.rules import guess_area, guess_priority
from triage.triage import DUPLICATE, NEW, REVIEW, Thresholds, Triager


def test_typo_and_accent_ticket_finds_search_bug(matcher):
    top = matcher.rank("serch doesnt find my cafe recipes", k=1)[0]
    assert top.bug.id == "BUG-105"


def test_clear_duplicate_gets_reply_with_workaround(matcher):
    r = Triager(matcher).triage("Exported PDF cuts off my wide table on the right")
    assert r.decision == DUPLICATE and r.duplicate_of == "BUG-113"
    assert "landscape" in r.reply_draft


def test_unrelated_ticket_is_new(matcher):
    r = Triager(matcher).triage("Is there a Linux version of the desktop app?")
    assert r.decision == NEW and r.duplicate_of is None
    assert r.priority == "P3"


def test_borderline_goes_to_review(matcher):
    r = Triager(matcher, Thresholds(duplicate=0.99, review=0.05)).triage("google login loop on safari")
    assert r.decision == REVIEW and r.duplicate_of == "BUG-109"


class FakeLLM:
    def __init__(self, answer):
        self.answer = answer

    def __call__(self, messages):
        return self.answer


def test_llm_can_reject_a_borderline_match(matcher):
    llm = LLMVerifier(FakeLLM('{"duplicate_of": null, "reason": "different feature"}'))
    r = Triager(matcher, Thresholds(0.99, 0.05), llm).triage("PDF export is missing all the images")
    assert r.decision == NEW and r.reason.startswith("LLM check")


def test_llm_cannot_invent_a_bug_id(matcher):
    llm = LLMVerifier(FakeLLM('{"duplicate_of": "BUG-999", "reason": "made up"}'))
    r = Triager(matcher, Thresholds(0.99, 0.05), llm).triage("google login loop on safari")
    assert r.decision == REVIEW  # unknown id ignored, lexical decision kept


def test_llm_garbage_falls_back(matcher):
    llm = LLMVerifier(FakeLLM("sure thing!"))
    r = Triager(matcher, Thresholds(0.99, 0.05), llm).triage("google login loop on safari")
    assert r.decision == REVIEW


def test_rules():
    assert guess_area("My invoice has no VAT number") == "billing"
    assert guess_area("blah") == "other"
    assert guess_priority("The app crashes on start", is_known_bug=True) == "P1"
    assert guess_priority("How do I change my email?", is_known_bug=False) == "P3"
    assert guess_priority("Bullet points disappear when pasting", is_known_bug=True) == "P2"
