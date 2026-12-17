"""Measure triage quality on labelled tickets."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from .matcher import DuplicateMatcher
from .triage import DUPLICATE, NEW, REVIEW, Thresholds, Triager


@dataclass
class Labelled:
    id: str
    text: str
    duplicate_of: str | None
    area: str


def load_labelled(path: str | Path) -> list[Labelled]:
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    return [Labelled(**json.loads(line)) for line in lines if line.strip()]


def retrieval_metrics(matcher: DuplicateMatcher, data: list[Labelled]) -> dict:
    dups = [d for d in data if d.duplicate_of]
    top1 = top3 = 0
    for d in dups:
        ids = [c.bug.id for c in matcher.rank(d.text, k=3)]
        top1 += ids[0] == d.duplicate_of
        top3 += d.duplicate_of in ids
    return {"duplicates": len(dups), "top1_accuracy": top1 / len(dups), "recall_at_3": top3 / len(dups)}


def single_threshold_f1(matcher: DuplicateMatcher, data: list[Labelled], threshold: float) -> dict:
    """Link to the top bug if score >= threshold, otherwise call it new."""
    tp = fp = fn = correct = 0
    for d in data:
        top = matcher.rank(d.text, k=1)[0]
        pred = top.bug.id if top.score >= threshold else None
        correct += pred == d.duplicate_of
        if pred is not None and pred == d.duplicate_of:
            tp += 1
        elif pred is not None:
            fp += 1
            if d.duplicate_of:
                fn += 1
        elif d.duplicate_of:
            fn += 1
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"threshold": threshold, "precision": precision, "recall": recall, "f1": f1, "accuracy": correct / len(data)}


def sweep(matcher: DuplicateMatcher, data: list[Labelled], lo: float = 0.10, hi: float = 0.60, step: float = 0.01) -> list[dict]:
    out, t = [], lo
    while t <= hi + 1e-9:
        out.append(single_threshold_f1(matcher, data, round(t, 2)))
        t += step
    return out


def best_threshold(matcher: DuplicateMatcher, data: list[Labelled]) -> dict:
    return max(sweep(matcher, data), key=lambda r: (r["f1"], r["accuracy"]))


def band_metrics(triager: Triager, data: list[Labelled]) -> dict:
    """How the two-threshold setup behaves: auto-linked, sent to review, called new."""
    auto = auto_ok = review = new = new_ok = area_ok = 0
    for d in data:
        r = triager.triage(d.text, d.id)
        area_ok += r.area == d.area
        if r.decision == DUPLICATE:
            auto += 1
            auto_ok += r.duplicate_of == d.duplicate_of
        elif r.decision == REVIEW:
            review += 1
        elif r.decision == NEW:
            new += 1
            new_ok += d.duplicate_of is None
    n = len(data)
    return {
        "tickets": n,
        "auto_linked": auto,
        "auto_link_precision": auto_ok / auto if auto else 0.0,
        "sent_to_review": review,
        "review_rate": review / n,
        "called_new": new,
        "new_issue_precision": new_ok / new if new else 0.0,
        "wrong_without_review": (auto - auto_ok) + (new - new_ok),
        "area_accuracy": area_ok / n,
    }


def holdout(bugs, data: list[Labelled], word_weight: float = 0.5) -> dict:
    """Tune the threshold on half the tickets and test on the other half (and back)."""
    matcher = DuplicateMatcher(bugs, word_weight)
    halves = (data[0::2], data[1::2])
    results = []
    for train, test in (halves, halves[::-1]):
        t = best_threshold(matcher, train)["threshold"]
        results.append(single_threshold_f1(matcher, test, t))
    return {k: sum(r[k] for r in results) / 2 for k in ("threshold", "precision", "recall", "f1", "accuracy")}


def full_report(bugs, data: list[Labelled], thresholds: Thresholds, word_weight: float = 0.5) -> dict:
    matcher = DuplicateMatcher(bugs, word_weight)
    return {
        "retrieval": retrieval_metrics(matcher, data),
        "best_single_threshold": best_threshold(matcher, data),
        "holdout_single_threshold": holdout(bugs, data, word_weight),
        "two_bands": {"thresholds": vars(thresholds), **band_metrics(Triager(matcher, thresholds), data)},
    }
