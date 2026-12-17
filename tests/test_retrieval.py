"""Tests for embedding, the Qdrant index, and retrieval with a threshold."""

import json
from dataclasses import replace

import pytest

from src.config import DATA_DIR, IndexSettings, RetrievalSettings
from src.ingestion import Chunk, ingest
from src.retrieval import PolicyRetriever, RetrievedChunk, merge_split_parts, point_id

CASES = json.loads((DATA_DIR / "evaluation" / "cases.json").read_text(encoding="utf-8"))
SUPPORTED = [c for c in CASES if not c["should_abstain"]]


@pytest.fixture(scope="module")
def chunks() -> list[Chunk]:
    return ingest()


@pytest.fixture(scope="module")
def retriever(chunks) -> PolicyRetriever:
    retriever = PolicyRetriever(RetrievalSettings())
    retriever.build(chunks)
    return retriever


def test_every_chunk_is_indexed_with_its_vector(retriever, chunks):
    collection = retriever.client.get_collection(retriever.index_settings.collection)
    assert retriever.client.count(retriever.index_settings.collection, exact=True).count == len(chunks)
    assert collection.config.params.vectors.size == retriever.embedder.dimension


def test_metadata_survives_vector_storage(retriever, chunks):
    points = retriever.client.retrieve(
        retriever.index_settings.collection, ids=[point_id(c.chunk_id) for c in chunks], with_payload=True
    )
    stored = {p.payload["chunk_id"]: Chunk(**p.payload) for p in points}
    assert stored == {c.chunk_id: c for c in chunks}
    for chunk in stored.values():
        assert chunk.source_id and chunk.title and chunk.text and chunk.chunk_index >= 1


def test_rebuild_replaces_instead_of_duplicating(chunks):
    retriever = PolicyRetriever(RetrievalSettings())
    assert retriever.build(chunks) == len(chunks)
    assert retriever.build(chunks) == len(chunks)


def test_on_disk_storage(tmp_path, chunks):
    retriever = PolicyRetriever(RetrievalSettings(), IndexSettings(storage_path=str(tmp_path / "qdrant")))
    assert retriever.build(chunks) == len(chunks)
    retriever.client.close()
    assert (tmp_path / "qdrant").exists()


def test_results_are_ranked_and_limited_to_top_k(retriever):
    result = retriever.search("How long does standard shipping take?")
    assert len(result.candidates) == retriever.settings.top_k
    assert [c.rank for c in result.candidates] == list(range(1, retriever.settings.top_k + 1))
    scores = [c.score for c in result.candidates]
    assert scores == sorted(scores, reverse=True)
    assert len(retriever.search("shipping", top_k=1).candidates) == 1


@pytest.mark.parametrize("case", SUPPORTED, ids=[c["id"] for c in SUPPORTED])
def test_supported_cases_retrieve_expected_source(retriever, case):
    result = retriever.search(case["question"])
    assert result.supported
    assert set(case["expected_sources"]) <= set(result.source_ids)


@pytest.mark.parametrize("case_id", ["eval-cafeteria", "eval-bicycle"])
def test_off_topic_questions_abstain(retriever, case_id):
    case = next(c for c in CASES if c["id"] == case_id)
    result = retriever.search(case["question"])
    assert not result.supported and result.source_ids == []


def test_threshold_controls_the_decision(retriever):
    strict = PolicyRetriever(replace(retriever.settings, min_score=0.99), embedder=retriever.embedder, client=retriever.client)
    result = strict.search("How long does standard shipping take?")
    assert result.candidates and not result.supported


def test_response_style_is_not_retrievable(retriever):
    result = retriever.search("Cite every policy claim with its source ID in square brackets.")
    assert "response-style" not in {c.chunk.source_id for c in result.candidates}


def _part(n: int, total: int, text: str, overlap: int, score: float) -> RetrievedChunk:
    chunk = Chunk(
        chunk_id=f"long#p1.{n}", source_id="long", title="Long", section=None, source_path="long.md",
        chunk_index=n, paragraph_index=1, part_index=n, part_count=total, text=text,
        char_start=0, char_end=len(text), has_overlap=overlap > 0, overlap_chars=overlap,
        overlap_from_chunk_id=f"long#p1.{n - 1}" if overlap else None,
        prev_chunk_id=f"long#p1.{n - 1}" if n > 1 else None,
        next_chunk_id=f"long#p1.{n + 1}" if n < total else None, token_count=10,
    )  # fmt: skip
    return RetrievedChunk(chunk=chunk, score=score, rank=n)


def test_merge_split_parts_removes_overlap():
    first = _part(1, 3, "A one. B two.", 0, 0.5)
    second = _part(2, 3, "B two. C three.", len("B two. "), 0.7)
    assert merge_split_parts([second, first]) == [("long", "A one. B two. C three.")]
