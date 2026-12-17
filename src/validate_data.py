"""Validate the three data layers before retrieval, training, and evaluation.

Datasets
--------
- Knowledge base:  data/knowledge_base/*.md  (source ID = file name without .md)
- Training:        data/training/instruction_examples.jsonl  (one JSON object per line)
- Evaluation:      data/evaluation/cases.json  (one JSON array of objects)

Rules
-----
1. Required fields   every record has exactly the expected fields.
2. Data types        every field has the expected type (str, list[str], bool).
3. Empty values      no empty strings, empty lists, or blank list items.
4. Duplicate IDs     IDs are unique inside a dataset and within ID lists.
5. Source validity   every source ID used anywhere exists in the knowledge base.
6. Citations         training contexts and answers cite only their listed sources;
                     answers cite at least one source unless they abstain;
                     evaluation terms are consistent with the expected sources.
7. Data leakage      no evaluation ID or question (exact or near-copy) appears in
                     the training data.

Errors fail the run (exit code 1). Warnings are reported but only fail the run
with --strict.

Usage
-----
    uv run python -m src.validate_data
    uv run python -m src.validate_data --strict
    uv run python -m src.validate_data --data-dir path/to/data
"""

from __future__ import annotations

import json
import re
import sys
from collections import Counter
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any

import click

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_DIR = PROJECT_ROOT / "data"

KNOWLEDGE_BASE_DIR = Path("knowledge_base")
TRAINING_FILE = Path("training") / "instruction_examples.jsonl"
EVALUATION_FILE = Path("evaluation") / "cases.json"

# Expected schema: field name -> type description used by check_field_type().
TRAINING_SCHEMA: dict[str, str] = {
    "id": "str",
    "reference_ids": "list[str]",
    "context": "str",
    "question": "str",
    "answer": "str",
}
EVALUATION_SCHEMA: dict[str, str] = {
    "id": "str",
    "question": "str",
    "expected_sources": "list[str]",
    "required_terms": "list[str]",
    "forbidden_terms": "list[str]",
    "should_abstain": "bool",
}
# These lists may legitimately be empty (e.g. unsupported questions).
EVALUATION_LISTS_ALLOWED_EMPTY = {"expected_sources", "required_terms", "forbidden_terms"}

# Source IDs are lowercase kebab-case, e.g. "account-security".
SOURCE_ID_PATTERN = re.compile(r"^[a-z0-9]+(?:-[a-z0-9]+)*$")
# Any [something] in an answer is treated as a citation.
CITATION_PATTERN = re.compile(r"\[([^\[\]]+)\]")
# Each context line must start with its source tag: "[refunds] ...".
CONTEXT_LINE_PATTERN = re.compile(r"^\[([^\[\]]+)\]\s*(.*)$")
# An answer without a citation is allowed only if it abstains, as the
# response-style policy requires: "say that the approved material is
# insufficient and escalate for manual review".
ABSTENTION_MARKERS = ("insufficient", "escalate")

# Leakage thresholds for normalized question similarity (0..1).
LEAKAGE_ERROR_SIMILARITY = 0.85
LEAKAGE_WARNING_SIMILARITY = 0.70


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------


@dataclass
class Issue:
    level: str  # "error" or "warning"
    dataset: str  # "knowledge_base", "training", "evaluation", "leakage"
    location: str  # file, line, or record ID
    message: str

    def __str__(self) -> str:
        return f"[{self.level.upper()}] {self.dataset} | {self.location}: {self.message}"


@dataclass
class ValidationReport:
    issues: list[Issue] = field(default_factory=list)
    counts: dict[str, int] = field(default_factory=dict)

    def error(self, dataset: str, location: str, message: str) -> None:
        self.issues.append(Issue("error", dataset, location, message))

    def warning(self, dataset: str, location: str, message: str) -> None:
        self.issues.append(Issue("warning", dataset, location, message))

    @property
    def errors(self) -> list[Issue]:
        return [issue for issue in self.issues if issue.level == "error"]

    @property
    def warnings(self) -> list[Issue]:
        return [issue for issue in self.issues if issue.level == "warning"]

    def is_valid(self, strict: bool = False) -> bool:
        return not self.errors and not (strict and self.warnings)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def normalize_text(text: str) -> str:
    """Lowercase, drop punctuation, and collapse whitespace for comparisons."""
    return " ".join(re.sub(r"[^a-z0-9\s-]", " ", text.lower()).split())


def collapse_whitespace(text: str) -> str:
    """Lowercase and join wrapped Markdown lines so phrases can be searched."""
    return " ".join(text.lower().split())


def check_field_type(value: Any, expected: str) -> bool:
    if expected == "str":
        return isinstance(value, str)
    if expected == "bool":
        return isinstance(value, bool)
    if expected == "list[str]":
        return isinstance(value, list) and all(isinstance(item, str) for item in value)
    raise ValueError(f"Unknown type description: {expected}")


def validate_record_schema(
    record: Any,
    schema: dict[str, str],
    dataset: str,
    location: str,
    report: ValidationReport,
    lists_allowed_empty: frozenset[str] | set[str] = frozenset(),
) -> bool:
    """Check fields, types, empty values, and duplicate list items.

    Returns True when the record is structurally sound enough for the
    cross-reference checks that follow.
    """
    if not isinstance(record, dict):
        report.error(dataset, location, f"record must be a JSON object, got {type(record).__name__}")
        return False

    sound = True
    missing = [name for name in schema if name not in record]
    for name in missing:
        report.error(dataset, location, f"missing required field '{name}'")
        sound = False
    for name in record:
        if name not in schema:
            report.warning(dataset, location, f"unexpected field '{name}'")

    for name, expected in schema.items():
        if name not in record:
            continue
        value = record[name]
        if not check_field_type(value, expected):
            report.error(
                dataset, location, f"field '{name}' must be {expected}, got {type(value).__name__}"
            )
            sound = False
            continue

        if expected == "str" and not value.strip():
            report.error(dataset, location, f"field '{name}' is empty")
            sound = False
        elif expected == "list[str]":
            if not value and name not in lists_allowed_empty:
                report.error(dataset, location, f"field '{name}' is an empty list")
                sound = False
            if any(not item.strip() for item in value):
                report.error(dataset, location, f"field '{name}' contains an empty value")
                sound = False
            duplicates = sorted(item for item, n in Counter(value).items() if n > 1)
            if duplicates:
                report.error(dataset, location, f"field '{name}' repeats {duplicates}")
    return sound


def report_duplicate_ids(ids: list[str], dataset: str, report: ValidationReport) -> None:
    for record_id, count in sorted(Counter(ids).items()):
        if count > 1:
            report.error(dataset, record_id, f"ID appears {count} times; IDs must be unique")


def report_unknown_sources(
    source_ids: list[str],
    known_sources: set[str],
    dataset: str,
    location: str,
    field_name: str,
    report: ValidationReport,
) -> None:
    for source_id in source_ids:
        if source_id not in known_sources:
            report.error(
                dataset,
                location,
                f"{field_name} '{source_id}' does not exist in the knowledge base",
            )


# ---------------------------------------------------------------------------
# Knowledge base
# ---------------------------------------------------------------------------


def validate_knowledge_base(kb_dir: Path, report: ValidationReport) -> dict[str, str]:
    """Return {source_id: document text} for every valid Markdown source."""
    dataset = "knowledge_base"
    sources: dict[str, str] = {}

    if not kb_dir.is_dir():
        report.error(dataset, str(kb_dir), "knowledge base directory does not exist")
        return sources

    paths = sorted(kb_dir.glob("*.md"))
    if not paths:
        report.error(dataset, str(kb_dir), "no Markdown (.md) sources found")
        return sources

    for other in sorted(kb_dir.iterdir()):
        if other.is_file() and other.suffix != ".md" and not other.name.startswith("."):
            report.warning(dataset, other.name, "non-Markdown file is ignored")

    seen_lower: dict[str, str] = {}
    for path in paths:
        source_id = path.stem
        location = path.name

        if not SOURCE_ID_PATTERN.match(source_id):
            report.error(
                dataset, location, "file name must be a lowercase kebab-case source ID, e.g. 'account-security.md'"
            )
        if source_id.lower() in seen_lower:
            report.error(dataset, location, f"duplicate source ID; clashes with {seen_lower[source_id.lower()]}")
        seen_lower[source_id.lower()] = location

        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            report.error(dataset, location, "file is not valid UTF-8")
            continue

        if not text.strip():
            report.error(dataset, location, "source is empty")
            continue

        lines = [line for line in text.splitlines() if line.strip()]
        if not lines[0].startswith("# ") or not lines[0][2:].strip():
            report.error(dataset, location, "first non-empty line must be a '# Title' heading")
        body = [line for line in lines[1:] if not line.startswith("#")]
        if not body:
            report.error(dataset, location, "source has a title but no policy text")

        sources[source_id] = text

    report.counts["knowledge_base"] = len(sources)
    return sources


# ---------------------------------------------------------------------------
# Training examples
# ---------------------------------------------------------------------------


def load_training(path: Path, report: ValidationReport) -> list[tuple[str, Any]]:
    """Return (location, record) pairs; location is 'line N'."""
    dataset = "training"
    if not path.is_file():
        report.error(dataset, str(path), "training file does not exist")
        return []

    records: list[tuple[str, Any]] = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        location = f"line {number}"
        if not line.strip():
            report.warning(dataset, location, "blank line in JSONL file")
            continue
        try:
            records.append((location, json.loads(line)))
        except json.JSONDecodeError as exc:
            report.error(dataset, location, f"invalid JSON ({exc.msg}); each line must be one JSON object")

    if not records:
        report.error(dataset, str(path), "training file contains no examples")
    return records


def validate_training_citations(
    record: dict[str, Any], location: str, known_sources: set[str], report: ValidationReport
) -> None:
    dataset = "training"
    reference_ids = set(record["reference_ids"])

    # Context: every line is "[source-id] text", and the tags match reference_ids.
    context_tags: set[str] = set()
    for line in record["context"].splitlines():
        if not line.strip():
            continue
        match = CONTEXT_LINE_PATTERN.match(line.strip())
        if not match:
            report.error(dataset, location, f"context line has no [source-id] tag: {line.strip()[:60]!r}")
            continue
        tag, text = match.groups()
        context_tags.add(tag)
        if not text.strip():
            report.error(dataset, location, f"context passage [{tag}] is empty")

    for tag in sorted(context_tags - reference_ids):
        report.error(dataset, location, f"context uses [{tag}] but it is not listed in reference_ids")
    for ref in sorted(reference_ids - context_tags):
        report.error(dataset, location, f"reference_ids lists '{ref}' but the context has no [{ref}] passage")
    report_unknown_sources(sorted(context_tags), known_sources, dataset, location, "context source", report)

    # Answer: cite only sources that were given in the context.
    citations = CITATION_PATTERN.findall(record["answer"])
    for citation in citations:
        if citation not in known_sources:
            report.error(dataset, location, f"answer cites [{citation}], which does not exist in the knowledge base")
        elif citation not in reference_ids:
            report.error(dataset, location, f"answer cites [{citation}], which is not in reference_ids")

    if not citations:
        answer = record["answer"].lower()
        if not all(marker in answer for marker in ABSTENTION_MARKERS):
            report.error(
                dataset,
                location,
                "answer has no [source-id] citation and is not an abstention "
                "(abstentions must say the material is 'insufficient' and 'escalate')",
            )


def validate_training(
    path: Path, known_sources: set[str], report: ValidationReport
) -> list[dict[str, Any]]:
    dataset = "training"
    valid: list[dict[str, Any]] = []
    ids: list[str] = []

    for line_location, record in load_training(path, report):
        record_id = record.get("id") if isinstance(record, dict) else None
        location = f"{line_location} ({record_id})" if isinstance(record_id, str) and record_id else line_location
        if isinstance(record_id, str) and record_id.strip():
            ids.append(record_id)

        if not validate_record_schema(record, TRAINING_SCHEMA, dataset, location, report):
            continue
        report_unknown_sources(record["reference_ids"], known_sources, dataset, location, "reference_id", report)
        validate_training_citations(record, location, known_sources, report)
        valid.append(record)

    report_duplicate_ids(ids, dataset, report)
    report.counts["training"] = len(ids)
    return valid


# ---------------------------------------------------------------------------
# Evaluation cases
# ---------------------------------------------------------------------------


def validate_evaluation_terms(
    record: dict[str, Any], location: str, sources: dict[str, str], report: ValidationReport
) -> None:
    dataset = "evaluation"
    expected = record["expected_sources"]
    required = record["required_terms"]
    forbidden = record["forbidden_terms"]

    # Supported vs. unsupported cases must be labelled consistently.
    if record["should_abstain"]:
        if expected:
            report.error(dataset, location, "should_abstain is true but expected_sources is not empty")
        if required:
            report.error(dataset, location, "should_abstain is true but required_terms is not empty")
    else:
        if not expected:
            report.error(dataset, location, "should_abstain is false but expected_sources is empty")
        if not required:
            report.error(dataset, location, "should_abstain is false but required_terms is empty")

    overlap = {t.lower() for t in required} & {t.lower() for t in forbidden}
    if overlap:
        report.error(dataset, location, f"terms are both required and forbidden: {sorted(overlap)}")

    # Required terms must be supported by the expected sources, and forbidden
    # claims must not be stated by them; otherwise the label contradicts the
    # knowledge base.
    known_expected = [source for source in expected if source in sources]
    if not known_expected:
        return
    evidence = " ".join(collapse_whitespace(sources[source]) for source in known_expected)
    for term in required:
        if collapse_whitespace(term) not in evidence:
            report.error(
                dataset, location, f"required term {term!r} does not appear in expected sources {known_expected}"
            )
    for term in forbidden:
        if collapse_whitespace(term) in evidence:
            report.error(
                dataset, location, f"forbidden term {term!r} is stated by expected sources {known_expected}"
            )


def validate_evaluation(
    path: Path, sources: dict[str, str], report: ValidationReport
) -> list[dict[str, Any]]:
    dataset = "evaluation"
    if not path.is_file():
        report.error(dataset, str(path), "evaluation file does not exist")
        return []
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        report.error(dataset, f"line {exc.lineno}", f"invalid JSON ({exc.msg})")
        return []
    if not isinstance(data, list):
        report.error(dataset, str(path), "evaluation file must contain a JSON array of cases")
        return []
    if not data:
        report.error(dataset, str(path), "evaluation file contains no cases")
        return []

    valid: list[dict[str, Any]] = []
    ids: list[str] = []
    for index, record in enumerate(data):
        record_id = record.get("id") if isinstance(record, dict) else None
        location = record_id if isinstance(record_id, str) and record_id.strip() else f"case #{index}"
        if isinstance(record_id, str) and record_id.strip():
            ids.append(record_id)

        if not validate_record_schema(
            record, EVALUATION_SCHEMA, dataset, location, report, EVALUATION_LISTS_ALLOWED_EMPTY
        ):
            continue
        report_unknown_sources(
            record["expected_sources"], set(sources), dataset, location, "expected_source", report
        )
        validate_evaluation_terms(record, location, sources, report)
        valid.append(record)

    report_duplicate_ids(ids, dataset, report)
    report.counts["evaluation"] = len(ids)

    supported = sum(1 for record in valid if not record["should_abstain"])
    if valid and supported == 0:
        report.warning(dataset, str(path), "no supported (answerable) cases")
    if valid and supported == len(valid):
        report.warning(dataset, str(path), "no unsupported cases; abstention cannot be evaluated")
    return valid


# ---------------------------------------------------------------------------
# Leakage between training and evaluation
# ---------------------------------------------------------------------------


def validate_leakage(
    training: list[dict[str, Any]],
    evaluation: list[dict[str, Any]],
    report: ValidationReport,
    error_similarity: float = LEAKAGE_ERROR_SIMILARITY,
    warning_similarity: float = LEAKAGE_WARNING_SIMILARITY,
) -> None:
    dataset = "leakage"

    training_ids = {record["id"] for record in training}
    for case in evaluation:
        if case["id"] in training_ids:
            report.error(dataset, case["id"], "evaluation ID is also used in the training data")

    training_texts = [
        (record["id"], normalize_text(record["question"]), normalize_text(record["context"] + " " + record["answer"]))
        for record in training
    ]
    for case in evaluation:
        question = normalize_text(case["question"])
        for training_id, training_question, training_body in training_texts:
            if question == training_question:
                report.error(dataset, case["id"], f"question is identical to training example {training_id}")
                continue
            if question and question in training_body:
                report.error(dataset, case["id"], f"question text appears inside training example {training_id}")
                continue
            similarity = SequenceMatcher(None, question, training_question).ratio()
            if similarity >= error_similarity:
                report.error(
                    dataset, case["id"], f"question is a near copy of {training_id} (similarity {similarity:.2f})"
                )
            elif similarity >= warning_similarity:
                report.warning(
                    dataset, case["id"], f"question is very similar to {training_id} (similarity {similarity:.2f})"
                )


# ---------------------------------------------------------------------------
# Entry points
# ---------------------------------------------------------------------------


def validate_all(data_dir: Path = DEFAULT_DATA_DIR) -> ValidationReport:
    """Run every check on the data directory and return the report."""
    report = ValidationReport()
    sources = validate_knowledge_base(data_dir / KNOWLEDGE_BASE_DIR, report)
    training = validate_training(data_dir / TRAINING_FILE, set(sources), report)
    evaluation = validate_evaluation(data_dir / EVALUATION_FILE, sources, report)
    validate_leakage(training, evaluation, report)
    return report


def print_report(report: ValidationReport, strict: bool) -> None:
    for issue in report.issues:
        click.secho(str(issue), fg="red" if issue.level == "error" else "yellow", err=issue.level == "error")

    counts = ", ".join(f"{name}: {count}" for name, count in report.counts.items())
    click.echo(f"\nChecked {counts}")
    click.echo(f"{len(report.errors)} error(s), {len(report.warnings)} warning(s)")
    if report.is_valid(strict):
        click.secho("Data validation passed.", fg="green")
    else:
        reason = "errors" if report.errors else "warnings (--strict)"
        click.secho(f"Data validation failed because of {reason}.", fg="red")


@click.command()
@click.option(
    "--data-dir",
    type=click.Path(file_okay=False, path_type=Path),
    default=DEFAULT_DATA_DIR,
    show_default=True,
    help="Folder containing knowledge_base/, training/, and evaluation/.",
)
@click.option("--strict", is_flag=True, help="Treat warnings as failures.")
def main(data_dir: Path, strict: bool) -> None:
    """Validate the knowledge base, training examples, and evaluation cases."""
    report = validate_all(data_dir)
    print_report(report, strict)
    sys.exit(0 if report.is_valid(strict) else 1)


if __name__ == "__main__":
    main()
