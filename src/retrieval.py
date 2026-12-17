"""Embed policy chunks, index them in Qdrant, and retrieve evidence.

- Embeddings: the pinned Sentence Transformers model; chunks are embedded as
  "title: text", questions as plain text; vectors are L2-normalized.
- Index: Qdrant local mode (in memory, or on disk with VECTOR_STORAGE_PATH),
  cosine distance. Every command rebuilds the collection from the current
  knowledge base, so the index never serves stale policy text.
- Point ID: a UUID derived from chunk_id, so rebuilding gives the same IDs.
- Payload: every Chunk field (source_id, title, chunk position, text, overlap
  links, ...), so the metadata survives vector storage.
- Search: top-k by cosine similarity. Hits below MIN_SCORE are not evidence;
  with no hit left, the question is unsupported and the system abstains.

Run:
    uv run python -m src.retrieval "How long does standard shipping take?"
    uv run python -m src.retrieval --cases     # all evaluation cases + threshold evidence
"""

from __future__ import annotations

import json
import uuid
from collections import defaultdict
from dataclasses import dataclass, field, replace

import click
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams

from src.config import (
    DATA_DIR,
    IndexSettings,
    RetrievalSettings,
    load_chunking_settings,
    load_retrieval_settings,
)
from src.embeddings import Embedder
from src.ingestion import Chunk, ingest

POINT_ID_NAMESPACE = uuid.UUID("6f1c2c0e-8d7a-4f1e-9a51-3f0b6c1d2e7a")


def point_id(chunk_id: str) -> str:
    return str(uuid.uuid5(POINT_ID_NAMESPACE, chunk_id))


@dataclass(frozen=True)
class RetrievedChunk:
    chunk: Chunk
    score: float  # cosine similarity
    rank: int  # 1-based


@dataclass(frozen=True)
class RetrievalResult:
    question: str
    candidates: list[RetrievedChunk]  # top-k, before the threshold
    hits: list[RetrievedChunk] = field(default_factory=list)  # candidates with score >= min_score
    min_score: float = 0.0

    @property
    def supported(self) -> bool:
        """False means abstain: no chunk is similar enough to count as evidence."""
        return bool(self.hits)

    @property
    def source_ids(self) -> list[str]:
        """Distinct source IDs of the evidence, best first (allowed citations)."""
        return list(dict.fromkeys(hit.chunk.source_id for hit in self.hits))


class PolicyRetriever:
    def __init__(
        self,
        settings: RetrievalSettings | None = None,
        index_settings: IndexSettings | None = None,
        embedder: Embedder | None = None,
        client: QdrantClient | None = None,
    ) -> None:
        self.settings = settings or load_retrieval_settings()
        self.index_settings = index_settings or IndexSettings()
        self.embedder = embedder or Embedder()
        self.client = client or (
            QdrantClient(path=self.index_settings.storage_path)
            if self.index_settings.storage_path
            else QdrantClient(":memory:")
        )

    @classmethod
    def from_knowledge_base(cls, settings: RetrievalSettings | None = None) -> PolicyRetriever:
        """Validate, chunk, embed, and index the current knowledge base."""
        retriever = cls(settings)
        retriever.build(ingest(load_chunking_settings(), retriever.embedder))
        return retriever

    def build(self, chunks: list[Chunk]) -> int:
        """(Re)create the collection and index every chunk with its metadata."""
        if not chunks:
            raise ValueError("No chunks to index")
        name = self.index_settings.collection
        if self.client.collection_exists(name):
            self.client.delete_collection(name)
        vectors = self.embedder.embed_documents([(c.title, c.text) for c in chunks])
        self.client.create_collection(name, vectors_config=VectorParams(size=vectors.shape[1], distance=Distance.COSINE))
        self.client.upsert(
            name,
            points=[
                PointStruct(id=point_id(chunk.chunk_id), vector=vector.tolist(), payload=chunk.model_dump())
                for chunk, vector in zip(chunks, vectors, strict=True)
            ],
            wait=True,
        )
        return self.client.count(name, exact=True).count

    def search(self, question: str, top_k: int | None = None) -> RetrievalResult:
        if not question.strip():
            raise ValueError("Question is empty")
        vector = self.embedder.embed_query(question).tolist()
        points = self.client.query_points(
            self.index_settings.collection, query=vector, limit=top_k or self.settings.top_k, with_payload=True
        ).points
        candidates = [
            RetrievedChunk(chunk=Chunk(**point.payload), score=float(point.score), rank=rank)
            for rank, point in enumerate(points, start=1)
        ]
        return RetrievalResult(
            question=question,
            candidates=candidates,
            hits=[c for c in candidates if c.score >= self.settings.min_score],
            min_score=self.settings.min_score,
        )


def merge_split_parts(hits: list[RetrievedChunk]) -> list[tuple[str, str]]:
    """Return (source_id, evidence text) passages, best first.

    Retrieved parts of the same split paragraph are joined in order, and the
    overlap a part repeats from the previous retrieved part is removed, so no
    evidence is given to the model twice.
    """
    groups: dict[tuple[str, int], list[RetrievedChunk]] = defaultdict(list)
    for hit in hits:
        groups[(hit.chunk.source_id, hit.chunk.paragraph_index)].append(hit)

    passages: list[tuple[float, str, str]] = []
    for (source_id, _), group in groups.items():
        parts = sorted(group, key=lambda h: h.chunk.part_index)
        text = parts[0].chunk.text
        for previous, current in zip(parts, parts[1:]):
            follows = current.chunk.overlap_from_chunk_id == previous.chunk.chunk_id
            text += " " + (current.chunk.new_text.lstrip() if follows else "... " + current.chunk.text)
        passages.append((max(h.score for h in group), source_id, text))
    return [(source_id, text) for _, source_id, text in sorted(passages, key=lambda p: -p[0])]


# ---------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------


def _print_result(result: RetrievalResult) -> None:
    for hit in result.candidates:
        mark = "evidence" if hit in result.hits else "below threshold"
        click.echo(f"  {hit.rank}. {hit.score:.3f}  {hit.chunk.chunk_id:<24} {mark}")
    decision = "answer" if result.supported else "abstain"
    click.echo(f"  -> {decision}; allowed citations: {result.source_ids or '-'}")


def _run_cases(retriever: PolicyRetriever) -> None:
    cases = json.loads((DATA_DIR / "evaluation" / "cases.json").read_text(encoding="utf-8"))
    supported_scores, unsupported_scores, correct = [], [], 0
    click.echo(f"{'case':<28}{'top-1':>7}  {'top-1 source':<18}{'expected':<18}{'decision':<9}ok")
    for case in cases:
        result = retriever.search(case["question"])
        top = result.candidates[0]
        (unsupported_scores if case["should_abstain"] else supported_scores).append(top.score)
        ok = result.supported != case["should_abstain"]
        correct += ok
        expected = ",".join(case["expected_sources"]) or "(abstain)"
        decision = "answer" if result.supported else "abstain"
        click.echo(
            f"{case['id']:<28}{top.score:>7.3f}  {top.chunk.source_id:<18}{expected:<18}{decision:<9}{'yes' if ok else 'NO'}"
        )
    click.echo(f"\nDecision accuracy at MIN_SCORE={retriever.settings.min_score}: {correct}/{len(cases)}")
    click.echo(f"Lowest top-1 score, supported cases:    {min(supported_scores):.3f}")
    click.echo(f"Highest top-1 score, unsupported cases: {max(unsupported_scores):.3f}")


@click.command()
@click.argument("question", required=False)
@click.option("--cases", is_flag=True, help="Run every evaluation case and show the threshold evidence.")
@click.option("--top-k", type=int, default=None, help="Override TOP_K.")
def main(question: str | None, cases: bool, top_k: int | None) -> None:
    """Build the index and retrieve evidence for a question."""
    settings = load_retrieval_settings()
    if top_k:
        settings = replace(settings, top_k=top_k)
    retriever = PolicyRetriever.from_knowledge_base(settings)
    click.echo(
        f"Indexed {retriever.client.count(retriever.index_settings.collection).count} chunks "
        f"(top_k={settings.top_k}, min_score={settings.min_score})\n"
    )
    if cases:
        _run_cases(retriever)
    elif question:
        click.echo(question)
        _print_result(retriever.search(question))
    else:
        raise click.UsageError("Give a QUESTION or --cases.")


if __name__ == "__main__":
    main()
