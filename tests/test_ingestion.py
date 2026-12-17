"""Tests for loading the knowledge base and chunking it."""

import shutil
from pathlib import Path

import pytest

from src.config import DATA_DIR, KNOWLEDGE_BASE_DIR
from src.ingestion import DataValidationError, load_documents, parse_markdown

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
