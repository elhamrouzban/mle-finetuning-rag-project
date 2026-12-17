"""Tests for the retrieval evaluation metrics and report."""

import json

import pytest

from src.config import DATA_DIR, RetrievalSettings
from src.embeddings import Embedder
from src.ingestion import ingest
from src.retrieval import PolicyRetriever
from src.retrieval_eval import THRESHOLDS, decision_accuracy, evaluate, markdown_report, ranking_metrics, save_report, threshold_row

CASES = json.loads((DATA_DIR / "evaluation" / "cases.json").read_text(encoding="utf-8"))


def test_ranking_metrics_by_hand():
    m = ranking_metrics(
        expected_sources=["refunds"],
        required_terms=["24 hours", "invoice"],
        ranked_sources=["shipping", "refunds", "refunds"],
        ranked_texts=["Ships in 3 days.", "Refunds within 24 HOURS.", "Send the invoice."],
        ks=(1, 3),
    )
    assert m["hit@1"] == 0.0 and m["hit@3"] == 1.0
    assert m["recall@1"] == 0.0 and m["recall@3"] == 1.0
    assert m["precision@1"] == 0.0 and m["precision@3"] == pytest.approx(2 / 3)
    assert m["terms@1"] == 0.0 and m["terms@3"] == 1.0  # case-insensitive
    assert m["mrr"] == 0.5


def test_ranking_metrics_with_two_expected_sources_and_no_hit():
    m = ranking_metrics(["refunds", "shipping"], [], ["incidents", "refunds"], ["a", "b"], ks=(2,))
    assert m["recall@2"] == 0.5
    assert m["terms@2"] == 1.0  # no required terms
    miss = ranking_metrics(["refunds"], ["x"], ["incidents"], ["a"], ks=(1,))
    assert miss["mrr"] == 0.0 and miss["hit@1"] == 0.0


def test_decision_accuracy_counts_answers_and_abstentions():
    scores, abstain = [0.8, 0.5, 0.6, 0.1], [False, False, True, True]
    assert decision_accuracy(scores, abstain, 0.3) == 3  # in-domain unsupported case answered
    assert decision_accuracy(scores, abstain, 0.55) == 2  # supported case at 0.5 now abstains
    assert decision_accuracy(scores, abstain, 0.9) == 2
    assert threshold_row(scores, abstain, 0.55) == {"correct": 2, "false_abstain": 1, "false_answer": 1}


@pytest.fixture(scope="module")
def report():
    embedder = Embedder()
    retriever = PolicyRetriever.in_memory(ingest(embedder=embedder), RetrievalSettings(), embedder)
    yield evaluate(retriever)
    retriever.close()


def test_report_covers_every_case(report):
    assert [r["id"] for r in report["cases"]] == [c["id"] for c in CASES]
    supported = [r for r in report["cases"] if not r["should_abstain"]]
    assert all("metrics" in r for r in supported)
    assert all("metrics" not in r for r in report["cases"] if r["should_abstain"])
    assert all(len(r["ranked_chunks"]) == 5 for r in report["cases"])


def test_retrieval_quality_on_current_data(report):
    ranking = report["summary"]["ranking"]
    assert ranking["hit@1"] == ranking["recall@3"] == ranking["mrr"] == 1.0
    assert ranking["terms@3"] == 1.0


def test_abstention_summary(report):
    abstention = report["summary"]["abstention"]
    assert abstention["false_abstain"] == []
    assert abstention["decision_correct"] == abstention["total_cases"] - len(abstention["false_answer"])
    assert set(abstention["threshold_sweep"]) == {f"{t:.2f}" for t in THRESHOLDS}
    assert f"{report['settings']['min_score']:.2f}" in abstention["best_thresholds"]


def test_similarity_and_threshold_gap(report):
    similarity = report["summary"]["similarity"]
    assert similarity["relevant_chunks_top3"]["mean"] > similarity["irrelevant_chunks_top3"]["mean"]
    gap = report["summary"]["abstention"]["separating_gap"]
    assert gap["from"] < gap["midpoint"] < gap["to"] == report["summary"]["abstention"]["lowest_supported_top1"]
    assert gap["min_score_inside"]


def test_saved_report(report, tmp_path):
    markdown, metrics = save_report(report, tmp_path)
    text = markdown.read_text()
    assert text == markdown_report(report)
    for heading in ("## Ranking Quality", "## Similarity Scores", "## Per Case", "## Threshold", "### Threshold Decision"):
        assert heading in text
    assert all(case["id"] in text for case in CASES)
    assert json.loads(metrics.read_text())["summary"] == report["summary"]
