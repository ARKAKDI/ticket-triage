from triage.cli import main
from triage.evaluate import best_threshold, full_report, retrieval_metrics, single_threshold_f1
from triage.triage import Thresholds


def test_dataset_shape(bugs, labelled):
    assert len(bugs) == 20
    assert len({b.id for b in bugs}) == 20
    known = {b.id for b in bugs}
    assert all(t.duplicate_of in known for t in labelled if t.duplicate_of)
    assert sum(t.duplicate_of is None for t in labelled) >= 10


def test_retrieval_quality_floor(matcher, labelled):
    m = retrieval_metrics(matcher, labelled)
    assert m["top1_accuracy"] >= 0.9
    assert m["recall_at_3"] >= 0.95


def test_threshold_extremes(matcher, labelled):
    everything_new = single_threshold_f1(matcher, labelled, 2.0)
    assert everything_new["recall"] == 0.0
    assert best_threshold(matcher, labelled)["f1"] > 0.8


def test_two_band_auto_links_are_precise(bugs, labelled):
    bands = full_report(bugs, labelled, Thresholds())["two_bands"]
    assert bands["auto_link_precision"] >= 0.95
    assert bands["review_rate"] <= 0.35


def test_cli_eval_and_batch(tmp_path, monkeypatch, capsys):
    from pathlib import Path

    monkeypatch.chdir(Path(__file__).resolve().parents[1])
    assert main(["eval"]) == 0
    assert "Retrieval on 30 duplicate tickets" in capsys.readouterr().out
    assert main(["batch", "data/tickets_labeled.jsonl", "--out", str(tmp_path)]) == 0
    assert (tmp_path / "triage.csv").read_text().startswith("ticket_id,decision")
