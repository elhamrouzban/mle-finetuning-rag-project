"""Tests for loading the knowledge base and chunking it."""

import shutil
from pathlib import Path

import pytest

from src.config import DATA_DIR, KNOWLEDGE_BASE_DIR, ChunkingSettings
from src.embeddings import Embedder, document_text
from src.ingestion import (
    Chunk,
    DataValidationError,
    Document,
    Paragraph,
    build_chunks,
    load_documents,
    parse_markdown,
)

# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------


def test_loads_every_source_with_id_and_title():
    documents = load_documents()
    assert [d.source_id for d in documents] == sorted(p.stem for p in KNOWLEDGE_BASE_DIR.glob("*.md"))
    refunds = next(d for d in documents if d.source_id == "refunds")
    assert refunds.title == "Refund and Duplicate Payment Policy"
    assert refunds.source_path == "data/knowledge_base/refunds.md"
    assert len(refunds.paragraphs) == 3


def test_paragraph_lines_are_joined_and_keep_all_text():
    for document in load_documents():
        source_text = (KNOWLEDGE_BASE_DIR / f"{document.source_id}.md").read_text(encoding="utf-8")
        body_words = " ".join(line for line in source_text.splitlines() if not line.startswith("#")).split()
        paragraph_words = " ".join(p.text for p in document.paragraphs).split()
        assert paragraph_words == body_words
        assert all("\n" not in p.text and "  " not in p.text for p in document.paragraphs)
        assert [p.index for p in document.paragraphs] == list(range(1, len(document.paragraphs) + 1))


def test_sections_are_kept(tmp_path: Path):
    path = tmp_path / "faq.md"
    path.write_text("# FAQ\n\nIntro text.\n\n## Billing\n\nPay by\ncard.\n", encoding="utf-8")
    document = parse_markdown(path)
    assert [(p.section, p.text) for p in document.paragraphs] == [(None, "Intro text."), ("Billing", "Pay by card.")]


def test_invalid_data_stops_ingestion(tmp_path: Path):
    data_dir = tmp_path / "data"
    shutil.copytree(DATA_DIR, data_dir)
    (data_dir / "knowledge_base" / "refunds.md").unlink()
    with pytest.raises(DataValidationError, match="refunds"):
        load_documents(data_dir / "knowledge_base", data_dir)


# ---------------------------------------------------------------------------
# Chunking
# ---------------------------------------------------------------------------

class WordCounter:
    """Fast stand-in tokenizer: one token per word plus [CLS] and [SEP]."""

    def __init__(self, max_length: int = 256) -> None:
        self.max_length = max_length

    def count(self, text: str) -> int:
        return len(text.split()) + 2


def make_document(*paragraphs: str, title: str = "Long Policy") -> Document:
    return Document(
        source_id="long-policy",
        title=title,
        source_path="data/knowledge_base/long-policy.md",
        paragraphs=tuple(Paragraph(index=i, section=None, text=t) for i, t in enumerate(paragraphs, start=1)),
    )


def long_paragraph(sentences: int = 30, words: int = 9) -> str:
    return " ".join(
        " ".join(f"s{n}w{k}" for k in range(1, words)) + f" s{n}end." for n in range(1, sentences + 1)
    )


def assert_parts_are_consistent(chunks: list[Chunk], paragraph: str, counter, limit: int) -> None:
    # No chunk is longer than the limit, title and overlap included.
    for chunk in chunks:
        assert chunk.token_count == counter.count(document_text(chunk.title, chunk.text))
        assert chunk.token_count <= limit
    # New text, without overlap, rebuilds the paragraph exactly: nothing lost or repeated.
    assert " ".join(paragraph[c.char_start : c.char_end] for c in chunks) == paragraph
    assert all(c.new_text == paragraph[c.char_start : c.char_end] for c in chunks)
    # Links and overlap metadata.
    by_id = {c.chunk_id: c for c in chunks}
    assert len(by_id) == len(chunks)
    for n, chunk in enumerate(chunks):
        assert (chunk.part_index, chunk.part_count) == (n + 1, len(chunks))
        assert chunk.prev_chunk_id == (chunks[n - 1].chunk_id if n else None)
        assert chunk.next_chunk_id == (chunks[n + 1].chunk_id if n + 1 < len(chunks) else None)
        assert chunk.has_overlap == (chunk.overlap_chars > 0) == (chunk.overlap_from_chunk_id is not None)
        if chunk.has_overlap:
            source = by_id[chunk.overlap_from_chunk_id]
            overlap = chunk.text[: chunk.overlap_chars].rstrip()
            assert source.text.endswith(overlap)
            assert paragraph[chunk.char_start - chunk.overlap_chars : chunk.char_start].rstrip() == overlap


def test_each_current_paragraph_is_one_chunk():
    settings = ChunkingSettings()
    documents = load_documents()
    chunks = build_chunks(documents, WordCounter(), settings)
    indexed = [d for d in documents if d.source_id not in settings.excluded_sources]
    assert len(chunks) == sum(len(d.paragraphs) for d in indexed)
    assert "response-style" not in {c.source_id for c in chunks}
    assert {c.source_id for c in chunks} <= {p.stem for p in KNOWLEDGE_BASE_DIR.glob("*.md")}
    assert len({c.chunk_id for c in chunks}) == len(chunks)
    for chunk in chunks:
        assert chunk.chunk_id == f"{chunk.source_id}#p{chunk.paragraph_index}.1"
        assert (chunk.part_index, chunk.part_count, chunk.has_overlap, chunk.overlap_chars) == (1, 1, False, 0)
        assert chunk.overlap_from_chunk_id is chunk.prev_chunk_id is chunk.next_chunk_id is None
        assert chunk.title and chunk.text and chunk.source_path.endswith(f"{chunk.source_id}.md")


def test_long_paragraph_is_split_with_overlap():
    paragraph = long_paragraph()
    counter, settings = WordCounter(), ChunkingSettings(max_chunk_tokens=40, chunk_overlap_tokens=10)
    chunks = build_chunks([make_document(paragraph)], counter, settings)
    assert len(chunks) > 3
    assert all(c.has_overlap for c in chunks[1:]) and not chunks[0].has_overlap
    # Overlap is one whole sentence (9 words fit the 10-token budget).
    assert chunks[1].text[: chunks[1].overlap_chars].strip().endswith("end.")
    assert_parts_are_consistent(chunks, paragraph, counter, 40)


def test_sentence_longer_than_limit_is_split_by_words():
    paragraph = " ".join(f"word{k}" for k in range(200))  # one sentence, no punctuation
    counter, settings = WordCounter(), ChunkingSettings(max_chunk_tokens=40, chunk_overlap_tokens=8)
    chunks = build_chunks([make_document(paragraph)], counter, settings)
    assert len(chunks) > 5
    assert all(c.overlap_chars and len(c.text[: c.overlap_chars].split()) <= 8 for c in chunks[1:])
    assert_parts_are_consistent(chunks, paragraph, counter, 40)


def test_limit_is_capped_by_model_max_length():
    paragraph = long_paragraph(10)
    counter, settings = WordCounter(max_length=30), ChunkingSettings(max_chunk_tokens=128, chunk_overlap_tokens=10)
    chunks = build_chunks([make_document(paragraph)], counter, settings)
    assert_parts_are_consistent(chunks, paragraph, counter, 30)


def test_zero_overlap():
    paragraph = long_paragraph(10)
    counter, settings = WordCounter(), ChunkingSettings(max_chunk_tokens=40, chunk_overlap_tokens=0)
    chunks = build_chunks([make_document(paragraph)], counter, settings)
    assert len(chunks) > 1 and not any(c.has_overlap for c in chunks)
    assert_parts_are_consistent(chunks, paragraph, counter, 40)


def test_no_overlap_between_paragraphs():
    first, second = long_paragraph(8), long_paragraph(8)
    counter, settings = WordCounter(), ChunkingSettings(max_chunk_tokens=40, chunk_overlap_tokens=10)
    chunks = build_chunks([make_document(first, second)], counter, settings)
    second_parts = [c for c in chunks if c.paragraph_index == 2]
    assert not second_parts[0].has_overlap and second_parts[0].prev_chunk_id is None
    assert [c.chunk_index for c in chunks] == list(range(1, len(chunks) + 1))
    assert_parts_are_consistent(second_parts, second, counter, 40)


def test_invalid_overlap_setting():
    with pytest.raises(ValueError, match="CHUNK_OVERLAP_TOKENS"):
        ChunkingSettings(max_chunk_tokens=40, chunk_overlap_tokens=30)


def test_real_tokenizer_respects_limit():
    """Uses the pinned embedding model's tokenizer (downloads it on first run)."""
    settings = ChunkingSettings()
    counter = Embedder().token_counter()
    limit = min(settings.max_chunk_tokens, counter.max_length)

    chunks = build_chunks(load_documents(), counter, settings)
    assert all(c.part_count == 1 and c.token_count <= limit for c in chunks)

    paragraph = " ".join(p.text for d in load_documents() for p in d.paragraphs)  # ~600 tokens
    long_chunks = build_chunks([make_document(paragraph)], counter, settings)
    assert len(long_chunks) > 4
    assert_parts_are_consistent(long_chunks, paragraph, counter, limit)
