import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from triage.evaluate import load_labelled  # noqa: E402
from triage.matcher import DuplicateMatcher, load_bugs  # noqa: E402


@pytest.fixture(scope="session")
def bugs():
    return load_bugs(ROOT / "data" / "known_bugs.json")


@pytest.fixture(scope="session")
def labelled():
    return load_labelled(ROOT / "data" / "tickets_labeled.jsonl")


@pytest.fixture(scope="session")
def matcher(bugs):
    return DuplicateMatcher(bugs)
