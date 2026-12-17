"""Triage one ticket: duplicate of a known bug, needs review, or new issue."""

from __future__ import annotations

from dataclasses import dataclass, field

from .matcher import Candidate, DuplicateMatcher
from .rules import guess_area, guess_priority

DUPLICATE = "duplicate"
REVIEW = "needs_review"
NEW = "new_issue"


@dataclass(frozen=True)
class Thresholds:
    duplicate: float = 0.40  # at or above: link to the known bug automatically
    review: float = 0.26  # between review and duplicate: a human (or the LLM check) decides


@dataclass
class Triage:
    ticket_id: str
    text: str
    decision: str
    duplicate_of: str | None
    score: float
    area: str
    priority: str
    candidates: list[Candidate] = field(default_factory=list)
    reply_draft: str = ""
    reason: str = ""

    def to_dict(self) -> dict:
        return {
            "ticket_id": self.ticket_id,
            "decision": self.decision,
            "duplicate_of": self.duplicate_of,
            "score": round(self.score, 3),
            "area": self.area,
            "priority": self.priority,
            "candidates": [f"{c.bug.id} ({c.score:.2f})" for c in self.candidates],
            "reason": self.reason,
            "reply_draft": self.reply_draft,
        }


def reply_for(candidate: Candidate) -> str:
    bug = candidate.bug
    title = bug.title[0].lower() + bug.title[1:]
    text = f"Thanks for reporting this. It's a known issue our team is working on: {title}."
    if bug.workaround:
        text += f" Until the fix ships, this should help: {bug.workaround}"
    return text


class Triager:
    def __init__(self, matcher: DuplicateMatcher, thresholds: Thresholds = Thresholds(), verifier=None) -> None:
        self.matcher = matcher
        self.t = thresholds
        self.verifier = verifier  # optional LLMVerifier for the review band

    def triage(self, text: str, ticket_id: str = "") -> Triage:
        cands = self.matcher.rank(text, k=3)
        top = cands[0]
        if top.score >= self.t.duplicate:
            decision, dup, reason = DUPLICATE, top.bug.id, "lexical match above the duplicate threshold"
        elif top.score >= self.t.review:
            decision, dup, reason = REVIEW, top.bug.id, "similar to a known bug, needs confirmation"
            if self.verifier is not None:
                verdict = self.verifier.verify(text, [c for c in cands if c.score >= self.t.review])
                if verdict is not None:
                    dup = verdict.duplicate_of
                    decision = DUPLICATE if dup else NEW
                    reason = f"LLM check: {verdict.reason}"
        else:
            decision, dup, reason = NEW, None, "no known bug is similar enough"

        matched = next((c for c in cands if c.bug.id == dup), None)
        area = matched.bug.area if matched else guess_area(text)
        return Triage(
            ticket_id=ticket_id,
            text=text,
            decision=decision,
            duplicate_of=dup,
            score=top.score,
            area=area,
            priority=guess_priority(text, is_known_bug=decision == DUPLICATE),
            candidates=cands,
            reply_draft=reply_for(matched) if matched and decision in (DUPLICATE, REVIEW) else "",
            reason=reason,
        )
