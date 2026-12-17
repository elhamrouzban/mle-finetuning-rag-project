"""Retrieve policy evidence from an existing Qdrant index.

Retrieval does not build anything: the index comes from the pipeline
(`uv run python -m src.pipeline`). Retrieval checks that the index was made
with the current embedding settings and embeds each question the same way.

- Search: top-k by cosine similarity. Hits below MIN_SCORE are not evidence;
  with no hit left, the question is unsupported and the system abstains.
- Split paragraphs: retrieved parts are merged without repeating the overlap.

Run:
    uv run python -m src.retrieval "How long does standard shipping take?"
    uv run python -m src.retrieval --cases     # all evaluation cases + threshold evidence
"""

from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import dataclass, field, replace
from pathlib import Path

import click
from qdrant_client import QdrantClient

from src.config import DATA_DIR, IndexSettings, RetrievalSettings, load_index_settings, load_retrieval_settings
from src.embeddings import Embedder
from src.indexing import build_index, open_client, read_index_info
from src.ingestion import Chunk


class IndexNotFoundError(RuntimeError):
    """No index on disk yet."""


class IndexMismatchError(RuntimeError):
    """The index was built with different embedding settings than the current ones."""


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
        client: QdrantClient,
        index_info: dict,
        embedder: Embedder,
        settings: RetrievalSettings | None = None,
    ) -> None:
        if index_info.get("embedding") != embedder.fingerprint():
            raise IndexMismatchError(
                "The index was built with different embedding settings than the current ones. "
                "Rebuild it with: uv run python -m src.pipeline"
            )
        self.client = client
        self.collection = index_info["collection"]
        self.index_info = index_info
        self.embedder = embedder
        self.settings = settings or load_retrieval_settings()

    @classmethod
    def open(
        cls,
        settings: RetrievalSettings | None = None,
        index_settings: IndexSettings | None = None,
        embedder: Embedder | None = None,
    ) -> PolicyRetriever:
        """Open the index the pipeline built on disk."""
        index_settings = index_settings or load_index_settings()
        info = read_index_info(index_settings)
        if info is None:
            raise IndexNotFoundError(
                f"No index at {index_settings.storage_path}. Build it with: uv run python -m src.pipeline"
            )
        return cls(open_client(index_settings), info, embedder or Embedder(), settings)

    @classmethod
    def in_memory(
        cls,
        chunks: list[Chunk],
        settings: RetrievalSettings | None = None,
        embedder: Embedder | None = None,
    ) -> PolicyRetriever:
        """Embed and index chunks in memory (tests and quick experiments)."""
        embedder = embedder or Embedder()
        client = QdrantClient(":memory:")
        vectors = embedder.embed_documents([(c.title, c.text) for c in chunks])
        info = build_index(chunks, vectors, embedder.fingerprint(), IndexSettings(), client)
        return cls(client, info, embedder, settings)

    def close(self) -> None:
        self.client.close()

    def search(self, question: str, top_k: int | None = None) -> RetrievalResult:
        if not question.strip():
            raise ValueError("Question is empty")
        vector = self.embedder.embed_query(question).tolist()
        points = self.client.query_points(
            self.collection, query=vector, limit=top_k or self.settings.top_k, with_payload=True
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
# Evaluation cases (used by the pipeline's check stage and the CLI)
# ---------------------------------------------------------------------------


def run_cases(retriever: PolicyRetriever, cases_path: Path = DATA_DIR / "evaluation" / "cases.json") -> dict:
    """Retrieve every evaluation case and summarize the threshold evidence."""
    cases = json.loads(cases_path.read_text(encoding="utf-8"))
    rows = []
    for case in cases:
        result = retriever.search(case["question"])
        top = result.candidates[0]
        rows.append(
            {
                "id": case["id"],
                "should_abstain": case["should_abstain"],
                "expected_sources": case["expected_sources"],
                "top1_score": round(top.score, 4),
                "top1_source": top.chunk.source_id,
                "retrieved_sources": result.source_ids,
                "expected_found": set(case["expected_sources"]) <= set(result.source_ids),
                "decision": "answer" if result.supported else "abstain",
                "decision_correct": result.supported != case["should_abstain"],
            }
        )
    supported = [r for r in rows if not r["should_abstain"]]
    unsupported = [r for r in rows if r["should_abstain"]]
    return {
        "min_score": retriever.settings.min_score,
        "top_k": retriever.settings.top_k,
        "cases": rows,
        "expected_source_found": sum(r["expected_found"] for r in supported),
        "supported_cases": len(supported),
        "decision_correct": sum(r["decision_correct"] for r in rows),
        "total_cases": len(rows),
        "lowest_supported_top1": min((r["top1_score"] for r in supported), default=None),
        "highest_unsupported_top1": max((r["top1_score"] for r in unsupported), default=None),
    }


def print_cases(summary: dict) -> None:
    click.echo(f"{'case':<28}{'top-1':>7}  {'top-1 source':<18}{'expected':<18}{'decision':<9}ok")
    for r in summary["cases"]:
        expected = ",".join(r["expected_sources"]) or "(abstain)"
        ok = "yes" if r["decision_correct"] else "NO"
        click.echo(
            f"{r['id']:<28}{r['top1_score']:>7.3f}  {r['top1_source']:<18}{expected:<18}{r['decision']:<9}{ok}"
        )
    click.echo(
        f"\nExpected source in top-{summary['top_k']}: {summary['expected_source_found']}/{summary['supported_cases']}"
    )
    click.echo(
        f"Decision accuracy at MIN_SCORE={summary['min_score']}: {summary['decision_correct']}/{summary['total_cases']}"
    )
    click.echo(f"Lowest top-1 score, supported cases:    {summary['lowest_supported_top1']:.3f}")
    click.echo(f"Highest top-1 score, unsupported cases: {summary['highest_unsupported_top1']:.3f}")


@click.command()
@click.argument("question", required=False)
@click.option("--cases", is_flag=True, help="Run every evaluation case and show the threshold evidence.")
@click.option("--top-k", type=int, default=None, help="Override TOP_K.")
def main(question: str | None, cases: bool, top_k: int | None) -> None:
    """Retrieve evidence for a question from the pipeline's index."""
    settings = load_retrieval_settings()
    if top_k:
        settings = replace(settings, top_k=top_k)
    try:
        retriever = PolicyRetriever.open(settings)
    except (IndexNotFoundError, IndexMismatchError) as exc:
        raise click.ClickException(str(exc)) from exc
    click.echo(f"Index: {retriever.index_info['points']} chunks (top_k={settings.top_k}, min_score={settings.min_score})\n")
    if cases:
        print_cases(run_cases(retriever))
    elif question:
        click.echo(question)
        result = retriever.search(question)
        for hit in result.candidates:
            mark = "evidence" if hit in result.hits else "below threshold"
            click.echo(f"  {hit.rank}. {hit.score:.3f}  {hit.chunk.chunk_id:<24} {mark}")
        click.echo(f"  -> {'answer' if result.supported else 'abstain'}; allowed citations: {result.source_ids or '-'}")
    else:
        raise click.UsageError("Give a QUESTION or --cases.")
    retriever.close()


if __name__ == "__main__":
    main()
