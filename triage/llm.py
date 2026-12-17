"""Optional LLM check for borderline matches.

Lexical similarity is good at ranking but bad at the yes/no question "is this
the same root cause?". For tickets in the review band only, the model reads the
ticket and the top candidates and answers in JSON. Its answer is accepted only
if it names one of the offered bugs (or none), so it cannot invent a bug id.
"""

from __future__ import annotations

import json
import os
import re
import urllib.request
from dataclasses import dataclass
from typing import Callable

from .matcher import Candidate

Complete = Callable[[list[dict]], str]

PROMPT = """You decide whether a customer support ticket describes the same problem as a known bug.
Same problem means the same root cause, not just the same feature area.

Ticket:
{ticket}

Known bugs:
{bugs}

Answer with JSON only: {{"duplicate_of": "<bug id or null>", "reason": "<one sentence>"}}"""


@dataclass
class Verdict:
    duplicate_of: str | None
    reason: str


class LLMVerifier:
    def __init__(self, complete: Complete) -> None:
        self.complete = complete

    def verify(self, ticket: str, candidates: list[Candidate]) -> Verdict | None:
        if not candidates:
            return None
        bugs = "\n".join(f"- {c.bug.id}: {c.bug.title}. {c.bug.description}" for c in candidates)
        try:
            answer = self.complete([{"role": "user", "content": PROMPT.format(ticket=ticket, bugs=bugs)}])
            raw = json.loads(re.search(r"\{.*\}", answer, re.S).group(0))  # type: ignore[union-attr]
        except Exception:
            return None  # fall back to the lexical decision
        dup = raw.get("duplicate_of") or None
        if dup not in {c.bug.id for c in candidates} | {None}:
            return None
        return Verdict(dup, str(raw.get("reason", ""))[:200])


def openrouter_complete(model: str) -> Complete:
    key = os.environ.get("OPENROUTER_API_KEY")
    if not key:
        raise RuntimeError("OPENROUTER_API_KEY is not set (see .env.example)")

    def complete(messages: list[dict]) -> str:
        body = json.dumps({"model": model, "messages": messages, "temperature": 0}).encode()
        req = urllib.request.Request(
            "https://openrouter.ai/api/v1/chat/completions",
            data=body,
            headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=60) as resp:
            return json.loads(resp.read())["choices"][0]["message"]["content"]

    return complete
