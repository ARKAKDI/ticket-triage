# ticket-triage

Matches incoming support tickets to known bugs, so agents stop re-filing the same
issue and customers get the known workaround in the first reply.

For each ticket it returns one of three decisions:

- **duplicate**: confidently the same as a known bug, linked automatically, with a reply draft that includes the workaround;
- **needs_review**: similar to a known bug but not certain, sent to a person (or to an optional LLM check);
- **new_issue**: nothing similar, goes to the normal queue with a guessed area and priority.

Pure Python standard library. No model download, no API key needed for the core.

## How matching works

```
ticket text ──> fold accents, stem, stopwords ──┬─ word TF-IDF (unigrams + bigrams) ─┐
                                                └─ character 3-5-gram TF-IDF ────────┴─> 0.5 / 0.5 blend
                                                                                         │
            known_bugs.json (title x2 + description) ────────────────────────────────────┘
                                                                                         ▼
                                          score >= 0.40  duplicate
                                   0.26 <= score <  0.40  needs_review ──(optional LLM yes/no)
                                          score <  0.26  new_issue
```

Word similarity catches the same wording; character n-grams catch typos and
word forms ("serch", "syncing", "café" vs "cafe"). Ranking with cheap similarity
and saving the expensive yes/no question for the borderline band keeps the LLM
bill small: in the eval below only 24% of tickets would reach it.

The LLM check ([`triage/llm.py`](triage/llm.py)) shows the model the ticket and
the top candidates and asks for JSON. An answer that names a bug that was not
offered, or that is not valid JSON, is ignored and the lexical decision stays.

## Quick start

```bash
git clone https://github.com/ARKAKDI/ticket-triage.git
cd ticket-triage
python -m pip install -r requirements-dev.txt

python -m triage eval                                    # quality on the labelled set
python -m triage batch data/tickets_labeled.jsonl        # triage a file, writes out/triage.csv
python -m triage one "the windows app wont sync a note with a huge picture in it"
python -m pytest -q                                      # 18 tests

# optional: let an LLM confirm borderline matches
cp .env.example .env   # add OPENROUTER_API_KEY
python -m triage --llm-model openai/gpt-4o-mini batch data/tickets_labeled.jsonl
```

## Results

The dataset is synthetic: 20 known bugs for a made-up note-taking app
([`data/known_bugs.json`](data/known_bugs.json)) and 42 tickets written the way
customers write ([`data/tickets_labeled.jsonl`](data/tickets_labeled.jsonl)):
30 duplicates in different words, often with typos, and 12 new issues. Several
new issues are deliberate near misses, such as "PDF export is missing images"
next to the known "PDF export cuts off wide tables".

```
$ python -m triage eval
Retrieval on 30 duplicate tickets: top-1 97%, recall@3 100%
Single threshold 0.26 (tuned on all): precision 93%, recall 93%, F1 0.93, accuracy 90%
Single threshold, 2-fold holdout: precision 81%, recall 97%, F1 0.88, accuracy 83%
Two bands (duplicate >= 0.40, review >= 0.26) on 42 tickets:
  auto-linked      20  precision 100%
  sent to review   10  (24% of tickets)
  called new       12  precision 83%
  wrong without review: 2, area accuracy 95%
```

How to read it:

- The right known bug is the top suggestion 97% of the time and in the top 3
  every time, so an agent looking at three suggestions almost never misses a duplicate.
- A single cut-off can't separate duplicates from new issues cleanly, which is
  why there is a review band. With two thresholds, every automatic link was
  correct, a quarter of tickets went to review, and 2 tickets were wrongly
  called new (two duplicates described in words the bug text does not use).
- The thresholds were picked on this small set, so the holdout row is the
  honest estimate for a single threshold. On real data, tune them on a few
  hundred labelled tickets with `python -m triage eval --json`.

Example of one ticket:

```json
{
  "decision": "needs_review",
  "duplicate_of": "BUG-101",
  "score": 0.373,
  "area": "sync",
  "priority": "P2",
  "candidates": ["BUG-101 (0.37)", "BUG-102 (0.22)", "BUG-115 (0.08)"],
  "reply_draft": "Thanks for reporting this. It's a known issue our team is working on: notes with large images stop syncing on Windows. Until the fix ships, this should help: Compress the image below 20 MB or attach it as a file instead of embedding it."
}
```

## Area and priority

When a ticket matches a known bug it takes that bug's area. Otherwise keyword
rules in [`triage/rules.py`](triage/rules.py) guess the area and priority:
P1 when the customer is blocked or money or data is at risk (crash, can't log in,
card declined, lost notes), P3 for questions and feature requests, P2 for the rest.
They are plain regular expressions on purpose, so a support lead can edit them.

## Project layout

```
data/known_bugs.json         known bugs with workarounds
data/tickets_labeled.jsonl   labelled tickets for evaluation
triage/text.py               accent folding, stemming, word and char n-grams
triage/vectors.py            sparse TF-IDF and cosine similarity
triage/matcher.py            blended ranking of known bugs
triage/triage.py             decision bands and reply drafts
triage/llm.py                optional LLM confirmation for the review band
triage/rules.py              area and priority rules
triage/evaluate.py           retrieval, threshold sweep, holdout and band metrics
```

## CI

[`ci.yml`](.github/workflows/ci.yml) runs the tests on Python 3.10 and 3.12 and
posts the eval output to the job summary on every push.

## License

MIT
