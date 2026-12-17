"""ticket-triage command line.

  python -m triage one "Search can't find my café note"
  python -m triage batch data/tickets_labeled.jsonl --out out
  python -m triage eval
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from pathlib import Path

from .evaluate import full_report, load_labelled
from .matcher import DuplicateMatcher, load_bugs
from .triage import Thresholds, Triager


def _load_env(path: str = ".env") -> None:
    if Path(path).exists():
        for line in Path(path).read_text().splitlines():
            if "=" in line and not line.lstrip().startswith("#"):
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip().strip("\"'"))


def _triager(args) -> Triager:
    matcher = DuplicateMatcher(load_bugs(args.bugs), args.word_weight)
    verifier = None
    if args.llm_model:
        from .llm import LLMVerifier, openrouter_complete

        verifier = LLMVerifier(openrouter_complete(args.llm_model))
    return Triager(matcher, Thresholds(args.duplicate_threshold, args.review_threshold), verifier)


def cmd_one(args) -> int:
    print(json.dumps(_triager(args).triage(args.text).to_dict(), indent=2, ensure_ascii=False))
    return 0


def cmd_batch(args) -> int:
    triager = _triager(args)
    rows = []
    for line in Path(args.tickets).read_text(encoding="utf-8").splitlines():
        if line.strip():
            t = json.loads(line)
            rows.append(triager.triage(t["text"], t.get("id", "")).to_dict())
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    with (out / "triage.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        for r in rows:
            writer.writerow({**r, "candidates": "; ".join(r["candidates"])})
    counts: dict[str, int] = {}
    for r in rows:
        counts[r["decision"]] = counts.get(r["decision"], 0) + 1
    print(f"{len(rows)} tickets: " + ", ".join(f"{k} {v}" for k, v in sorted(counts.items())))
    for r in rows:
        dup = r["duplicate_of"] or "-"
        print(f"{r['ticket_id']:<7} {r['decision']:<13} {dup:<8} {r['score']:.2f}  {r['area']:<13} {r['priority']}")
    print(f"Saved {out / 'triage.csv'}", file=sys.stderr)
    return 0


def _pct(x: float) -> str:
    return f"{x:.0%}"


def cmd_eval(args) -> int:
    report = full_report(
        load_bugs(args.bugs),
        load_labelled(args.tickets),
        Thresholds(args.duplicate_threshold, args.review_threshold),
        args.word_weight,
    )
    if args.json:
        print(json.dumps(report, indent=2))
        return 0
    r, b, h, bands = (report[k] for k in ("retrieval", "best_single_threshold", "holdout_single_threshold", "two_bands"))
    print(f"Retrieval on {r['duplicates']} duplicate tickets: top-1 {_pct(r['top1_accuracy'])}, recall@3 {_pct(r['recall_at_3'])}")
    print(
        f"Single threshold {b['threshold']:.2f} (tuned on all): precision {_pct(b['precision'])}, "
        f"recall {_pct(b['recall'])}, F1 {b['f1']:.2f}, accuracy {_pct(b['accuracy'])}"
    )
    print(
        f"Single threshold, 2-fold holdout: precision {_pct(h['precision'])}, recall {_pct(h['recall'])}, "
        f"F1 {h['f1']:.2f}, accuracy {_pct(h['accuracy'])}"
    )
    t = bands["thresholds"]
    print(f"Two bands (duplicate >= {t['duplicate']:.2f}, review >= {t['review']:.2f}) on {bands['tickets']} tickets:")
    print(f"  auto-linked     {bands['auto_linked']:>3}  precision {_pct(bands['auto_link_precision'])}")
    print(f"  sent to review  {bands['sent_to_review']:>3}  ({_pct(bands['review_rate'])} of tickets)")
    print(f"  called new      {bands['called_new']:>3}  precision {_pct(bands['new_issue_precision'])}")
    print(f"  wrong without review: {bands['wrong_without_review']}, area accuracy {_pct(bands['area_accuracy'])}")
    return 0


def main(argv: list[str] | None = None) -> int:
    _load_env()
    parser = argparse.ArgumentParser(prog="triage", description="Match support tickets to known bugs.")
    parser.add_argument("--bugs", default="data/known_bugs.json")
    parser.add_argument("--word-weight", type=float, default=0.5, help="blend of word vs character similarity")
    parser.add_argument("--duplicate-threshold", type=float, default=Thresholds.duplicate)
    parser.add_argument("--review-threshold", type=float, default=Thresholds.review)
    parser.add_argument("--llm-model", help="OpenRouter model to confirm borderline matches")
    sub = parser.add_subparsers(dest="command", required=True)

    one = sub.add_parser("one", help="triage a single ticket text")
    one.add_argument("text")
    one.set_defaults(func=cmd_one)

    batch = sub.add_parser("batch", help="triage a .jsonl file of tickets")
    batch.add_argument("tickets")
    batch.add_argument("--out", default="out")
    batch.set_defaults(func=cmd_batch)

    ev = sub.add_parser("eval", help="measure quality on labelled tickets")
    ev.add_argument("--tickets", default="data/tickets_labeled.jsonl")
    ev.add_argument("--json", action="store_true")
    ev.set_defaults(func=cmd_eval)

    args = parser.parse_args(argv)
    return args.func(args)
