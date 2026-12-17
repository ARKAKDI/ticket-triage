"""Area and priority rules for tickets that do not match a known bug.

These are intentionally simple keyword rules: readable, easy for a support lead
to edit, and good enough to put a ticket in the right queue.
"""

from __future__ import annotations

import re

from .text import fold

AREA_KEYWORDS = {
    "billing": r"invoice|vat|card|charged|refund|price|plan|subscription|payment|checkout",
    "auth": r"log ?in|sign ?in|password|2fa|two.factor|authenticator|sso",
    "sync": r"sync|devices?|phone and laptop|not updat",
    "search": r"search",
    "export": r"export|pdf|markdown",
    "import": r"import|evernote|enex",
    "sharing": r"share|shared|guest|link|comment",
    "editor": r"editor|paste|format|bullet|checkbox|code block|dark mode|font",
    "api": r"\bapi\b|endpoint|http \d{3}|\b(get|post|put) /",
    "desktop": r"desktop|mac app|windows app|linux|crash",
    "mobile": r"android|iphone|ipad|ios|mobile|galaxy|keyboard",
    "notifications": r"reminder|notification",
    "account": r"account|email address|delete my|username",
}

P1 = (
    r"(notes?|data|work|everything) (is |are |was |were )?(lost|gone|deleted)|lost (my|all)|data loss|"
    r"crash|can'?t log ?in|cannot log ?in|log ?in loop|login loop|locked out|declined|charged twice|"
    r"hacked|security|blank (white )?page"
)
P3 = r"^(how (do|can) i|is there|do you have)|can you add|feature request|would be nice|suggestion"


def guess_area(text: str) -> str:
    t = fold(text)
    scores = {area: len(re.findall(pattern, t)) for area, pattern in AREA_KEYWORDS.items()}
    area, hits = max(scores.items(), key=lambda kv: kv[1])
    return area if hits else "other"


def guess_priority(text: str, is_known_bug: bool) -> str:
    """P1: blocks the customer or risks data/money. P3: question or idea. P2: the rest."""
    t = fold(text).strip()
    if re.search(P1, t):
        return "P1"
    if not is_known_bug and re.search(P3, t):
        return "P3"
    return "P2"
