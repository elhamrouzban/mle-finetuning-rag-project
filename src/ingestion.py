"""Load the Markdown knowledge base and split it into retrievable chunks.

Loading
-------
- source_id = file name without ".md" (the ID used in citations).
- title     = the first "# Title" line.
- paragraphs are separated by blank lines; wrapped lines are joined with one
  space. A "## Section" heading is kept as the section of the paragraphs
  below it.

Chunking
--------
- One paragraph = one chunk when "title: paragraph" fits the token limit.
- A longer paragraph is split at sentence boundaries; a sentence that is too
  long on its own is split at word boundaries. No text is ever dropped.
- Parts of a split paragraph overlap: each part starts with the last one or
  two sentences (or the last words) of the previous part, within
  CHUNK_OVERLAP_TOKENS. The overlap counts toward the token limit.
- No overlap between different paragraphs: each one is a separate rule.
- Token counts use the embedding model's own tokenizer, including special
  tokens; the limit is min(MAX_CHUNK_TOKENS, model max_seq_length).

Run: uv run python -m src.ingestion
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Protocol

import click
from pydantic import BaseModel, ConfigDict

from src.config import DATA_DIR, KNOWLEDGE_BASE_DIR, PROJECT_ROOT, ChunkingSettings, load_chunking_settings
from src.validate_data import validate_all

logger = logging.getLogger(__name__)


class DataValidationError(RuntimeError):
    """Raised when the data fails validation, so nothing is ingested."""


class Paragraph(BaseModel):
    model_config = ConfigDict(frozen=True)

    index: int  # 1-based position in the document
    section: str | None
    text: str


class Document(BaseModel):
    model_config = ConfigDict(frozen=True)

    source_id: str
    title: str
    source_path: str  # relative to the project root
    paragraphs: tuple[Paragraph, ...]


HEADING_PATTERN = re.compile(r"^(#{1,6})\s+(.*\S)\s*$")


def _relative(path: Path) -> str:
    try:
        return path.resolve().relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return path.as_posix()


def parse_markdown(path: Path) -> Document:
    """Parse one Markdown source into its title and paragraphs."""
    title: str | None = None
    section: str | None = None
    paragraphs: list[Paragraph] = []
    lines: list[str] = []

    def flush() -> None:
        if lines:
            text = " ".join(" ".join(lines).split())
            paragraphs.append(Paragraph(index=len(paragraphs) + 1, section=section, text=text))
            lines.clear()

    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        heading = HEADING_PATTERN.match(line)
        if heading:
            flush()
            level, text = len(heading.group(1)), heading.group(2)
            if level == 1 and title is None:
                title = text
            else:
                section = text
        elif not line:
            flush()
        else:
            lines.append(line)
    flush()

    if title is None:
        raise ValueError(f"{path.name}: missing '# Title' heading")
    if not paragraphs:
        raise ValueError(f"{path.name}: no policy text")
    return Document(
        source_id=path.stem,
        title=title,
        source_path=_relative(path),
        paragraphs=tuple(paragraphs),
    )


def load_documents(
    kb_dir: Path = KNOWLEDGE_BASE_DIR,
    data_dir: Path | None = DATA_DIR,
) -> list[Document]:
    """Validate the data, then load every Markdown source in a stable order.

    Pass data_dir=None to skip validation (e.g. for a standalone folder).
    """
    if data_dir is not None:
        report = validate_all(data_dir)
        if report.errors:
            details = "\n".join(str(issue) for issue in report.errors)
            raise DataValidationError(f"Data validation failed; fix these before ingestion:\n{details}")
    return [parse_markdown(path) for path in sorted(kb_dir.glob("*.md"))]


# ---------------------------------------------------------------------------
# Chunks
# ---------------------------------------------------------------------------


class Chunk(BaseModel):
    """One retrievable unit. All fields are stored as vector-store payload;
    only embedding_text() (title + text) is embedded."""

    model_config = ConfigDict(frozen=True)

    chunk_id: str  # "<source_id>#p<paragraph>.<part>", e.g. "refunds#p2.1"
    source_id: str  # cited as [source_id]
    title: str
    section: str | None
    source_path: str
    chunk_index: int  # 1-based position of the chunk in its document
    paragraph_index: int  # 1-based paragraph the chunk comes from
    part_index: int  # 1-based part of that paragraph
    part_count: int  # number of parts the paragraph was split into
    text: str  # overlap + new text, exactly as in the source paragraph
    char_start: int  # start of the NEW text inside the paragraph
    char_end: int  # end of the new text inside the paragraph
    has_overlap: bool
    overlap_chars: int  # leading characters of `text` repeated from the previous part
    overlap_from_chunk_id: str | None
    prev_chunk_id: str | None  # previous part of the same paragraph
    next_chunk_id: str | None  # next part of the same paragraph
    token_count: int  # tokens of embedding_text(), including special tokens

    @property
    def new_text(self) -> str:
        return self.text[self.overlap_chars :]


def embedding_text(title: str, text: str) -> str:
    """The exact string given to the embedding model for a chunk or query."""
    return f"{title}: {text}"


class TokenCounter(Protocol):
    max_length: int

    def count(self, text: str) -> int:
        """Number of tokens the model sees for text, special tokens included."""


class HuggingFaceTokenCounter:
    """Counts tokens with the embedding model's tokenizer."""

    def __init__(self, tokenizer, max_length: int) -> None:
        self.tokenizer = tokenizer
        self.max_length = max_length

    def count(self, text: str) -> int:
        return len(self.tokenizer(text, add_special_tokens=True, truncation=False, verbose=False)["input_ids"])


@lru_cache(maxsize=2)
def load_embedding_model(name: str, revision: str):
    """Load the embedding model once per process (shared by chunking and retrieval)."""
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(name, revision=revision, device="cpu")


def load_token_counter(settings: ChunkingSettings) -> HuggingFaceTokenCounter:
    model = load_embedding_model(settings.embedding_model, settings.embedding_revision)
    return HuggingFaceTokenCounter(model.tokenizer, model.max_seq_length)


@dataclass(frozen=True)
class _Span:
    start: int
    end: int


SENTENCE_BOUNDARY = re.compile(r"(?<=[.!?])[\"')\]]*( )")


def _sentence_spans(text: str) -> list[_Span]:
    spans, start = [], 0
    for match in SENTENCE_BOUNDARY.finditer(text):
        spans.append(_Span(start, match.start(1)))
        start = match.end(1)
    spans.append(_Span(start, len(text)))
    return [span for span in spans if span.end > span.start]


def _word_spans(text: str, span: _Span) -> list[_Span]:
    return [
        _Span(span.start + m.start(), span.start + m.end()) for m in re.finditer(r"\S+", text[span.start : span.end])
    ]


class _ParagraphSplitter:
    def __init__(self, title: str, text: str, counter: TokenCounter, limit: int, overlap_tokens: int) -> None:
        self.title, self.text = title, text
        self.counter, self.limit, self.overlap_tokens = counter, limit, overlap_tokens
        self.special_tokens = counter.count("")

    def chunk_tokens(self, start: int, end: int) -> int:
        return self.counter.count(embedding_text(self.title, self.text[start:end]))

    def raw_tokens(self, start: int, end: int) -> int:
        return self.counter.count(self.text[start:end]) - self.special_tokens

    def units(self) -> list[_Span]:
        """Sentences, with any sentence too long to share a chunk with an
        overlap split into word groups."""
        unit_limit = self.limit - self.overlap_tokens
        units: list[_Span] = []
        for sentence in _sentence_spans(self.text):
            if self.chunk_tokens(sentence.start, sentence.end) <= unit_limit:
                units.append(sentence)
                continue
            group: _Span | None = None
            for word in _word_spans(self.text, sentence):
                if self.chunk_tokens(word.start, word.end) > unit_limit:
                    raise ValueError(
                        f"A single word in '{self.title}' exceeds the chunk limit: {self.text[word.start:word.end][:40]!r}"
                    )
                if group and self.chunk_tokens(group.start, word.end) <= unit_limit:
                    group = _Span(group.start, word.end)
                else:
                    if group:
                        units.append(group)
                    group = word
            if group:
                units.append(group)
        return units

    def overlap_start(self, previous: list[_Span]) -> int | None:
        """Start of the overlap taken from the end of the previous part."""
        if self.overlap_tokens <= 0:
            return None
        end = previous[-1].end
        for count in (2, 1):  # prefer two whole sentences, then one
            if len(previous) >= count and self.raw_tokens(previous[-count].start, end) <= self.overlap_tokens:
                return previous[-count].start
        words = _word_spans(self.text, previous[-1])
        for word in words[1:]:  # longest tail of the last unit that fits
            if self.raw_tokens(word.start, end) <= self.overlap_tokens:
                return word.start
        return None

    def split(self) -> list[tuple[int, int, int]]:
        """Return (text_start, char_start, char_end) for each part."""
        if self.chunk_tokens(0, len(self.text)) <= self.limit:
            return [(0, 0, len(self.text))]

        units = self.units()
        parts: list[tuple[int, int, int]] = []
        previous: list[_Span] = []
        i = 0
        while i < len(units):
            text_start = units[i].start
            if previous:
                overlap = self.overlap_start(previous)
                if overlap is not None and self.chunk_tokens(overlap, units[i].end) <= self.limit:
                    text_start = overlap
            j = i + 1
            while j < len(units) and self.chunk_tokens(text_start, units[j].end) <= self.limit:
                j += 1
            parts.append((text_start, units[i].start, units[j - 1].end))
            previous = units[i:j]
            i = j
        return parts


def chunk_document(document: Document, counter: TokenCounter, settings: ChunkingSettings) -> list[Chunk]:
    limit = min(settings.max_chunk_tokens, counter.max_length)
    chunks: list[Chunk] = []
    for paragraph in document.paragraphs:
        splitter = _ParagraphSplitter(document.title, paragraph.text, counter, limit, settings.chunk_overlap_tokens)
        parts = splitter.split()
        if len(parts) > 1:
            logger.info(
                "Split %s paragraph %d into %d overlapping parts (limit %d tokens).",
                document.source_id,
                paragraph.index,
                len(parts),
                limit,
            )
        ids = [f"{document.source_id}#p{paragraph.index}.{n}" for n in range(1, len(parts) + 1)]
        for n, (text_start, char_start, char_end) in enumerate(parts):
            text = paragraph.text[text_start:char_end]
            has_overlap = text_start < char_start
            chunks.append(
                Chunk(
                    chunk_id=ids[n],
                    source_id=document.source_id,
                    title=document.title,
                    section=paragraph.section,
                    source_path=document.source_path,
                    chunk_index=len(chunks) + 1,
                    paragraph_index=paragraph.index,
                    part_index=n + 1,
                    part_count=len(parts),
                    text=text,
                    char_start=char_start,
                    char_end=char_end,
                    has_overlap=has_overlap,
                    overlap_chars=char_start - text_start,
                    overlap_from_chunk_id=ids[n - 1] if has_overlap else None,
                    prev_chunk_id=ids[n - 1] if n > 0 else None,
                    next_chunk_id=ids[n + 1] if n + 1 < len(parts) else None,
                    token_count=counter.count(embedding_text(document.title, text)),
                )
            )
    return chunks


def build_chunks(
    documents: list[Document],
    counter: TokenCounter,
    settings: ChunkingSettings,
) -> list[Chunk]:
    """Chunk every document except the excluded sources (e.g. response-style)."""
    chunks: list[Chunk] = []
    for document in documents:
        if document.source_id in settings.excluded_sources:
            logger.info("Excluded %s from the index (used in the prompt instead).", document.source_id)
            continue
        chunks.extend(chunk_document(document, counter, settings))
    return chunks


def ingest(settings: ChunkingSettings | None = None) -> list[Chunk]:
    """Validate, load, and chunk the knowledge base with the configured model."""
    settings = settings or load_chunking_settings()
    return build_chunks(load_documents(), load_token_counter(settings), settings)


@click.command()
@click.option("--json", "as_json", is_flag=True, help="Print every chunk with all metadata as JSON.")
def main(as_json: bool) -> None:
    """Load and chunk the knowledge base and show the chunks."""
    logging.basicConfig(level=logging.WARNING, format="%(message)s")
    logger.setLevel(logging.INFO)
    settings = load_chunking_settings()
    chunks = ingest(settings)
    if as_json:
        click.echo(json.dumps([chunk.model_dump() for chunk in chunks], indent=2, ensure_ascii=False))
        return
    click.echo(f"{'chunk_id':<26}{'tokens':>7}  {'overlap from':<26}text")
    for chunk in chunks:
        preview = chunk.text if len(chunk.text) <= 60 else chunk.text[:57] + "..."
        click.echo(f"{chunk.chunk_id:<26}{chunk.token_count:>7}  {chunk.overlap_from_chunk_id or '-':<26}{preview}")
    sources = sorted({chunk.source_id for chunk in chunks})
    click.echo(f"\n{len(chunks)} chunks from {len(sources)} sources: {', '.join(sources)}")
    click.echo(f"Limit {settings.max_chunk_tokens} tokens, overlap {settings.chunk_overlap_tokens} tokens")


if __name__ == "__main__":
    main()
