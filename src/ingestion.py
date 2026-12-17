"""Load the Markdown knowledge base and split it into retrievable chunks.

Loading
-------
- source_id = file name without ".md" (the ID used in citations).
- title     = the first "# Title" line.
- paragraphs are separated by blank lines; wrapped lines are joined with one
  space. A "## Section" heading is kept as the section of the paragraphs
  below it.
"""

from __future__ import annotations

import re
from pathlib import Path

from pydantic import BaseModel, ConfigDict

from src.config import DATA_DIR, KNOWLEDGE_BASE_DIR, PROJECT_ROOT
from src.validate_data import validate_all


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
