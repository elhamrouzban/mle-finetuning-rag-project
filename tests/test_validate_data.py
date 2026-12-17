"""Data-contract tests: the real data must pass, and broken copies must fail."""

import json
import shutil
from pathlib import Path

import pytest

from src.validate_data import DEFAULT_DATA_DIR, EVALUATION_FILE, TRAINING_FILE, validate_all


def test_supplied_data_is_valid():
    report = validate_all(DEFAULT_DATA_DIR)
    assert report.errors == [], "\n".join(map(str, report.errors))
    assert report.warnings == [], "\n".join(map(str, report.warnings))


@pytest.fixture
def data_dir(tmp_path: Path) -> Path:
    target = tmp_path / "data"
    shutil.copytree(DEFAULT_DATA_DIR, target)
    return target


def read_training(data_dir: Path) -> list[dict]:
    lines = (data_dir / TRAINING_FILE).read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


def write_training(data_dir: Path, records: list[dict]) -> None:
    text = "".join(json.dumps(record) + "\n" for record in records)
    (data_dir / TRAINING_FILE).write_text(text, encoding="utf-8")


def read_evaluation(data_dir: Path) -> list[dict]:
    return json.loads((data_dir / EVALUATION_FILE).read_text(encoding="utf-8"))


def write_evaluation(data_dir: Path, cases: list[dict]) -> None:
    (data_dir / EVALUATION_FILE).write_text(json.dumps(cases, indent=2), encoding="utf-8")


def error_messages(data_dir: Path) -> str:
    return "\n".join(str(issue) for issue in validate_all(data_dir).errors)


def test_missing_field(data_dir):
    records = read_training(data_dir)
    del records[0]["answer"]
    write_training(data_dir, records)
    assert "missing required field 'answer'" in error_messages(data_dir)


def test_wrong_type(data_dir):
    cases = read_evaluation(data_dir)
    cases[0]["should_abstain"] = "false"
    write_evaluation(data_dir, cases)
    assert "field 'should_abstain' must be bool" in error_messages(data_dir)


def test_empty_value(data_dir):
    records = read_training(data_dir)
    records[0]["question"] = "   "
    write_training(data_dir, records)
    assert "field 'question' is empty" in error_messages(data_dir)


def test_duplicate_training_id(data_dir):
    records = read_training(data_dir)
    records[1]["id"] = records[0]["id"]
    write_training(data_dir, records)
    assert "IDs must be unique" in error_messages(data_dir)


def test_duplicate_evaluation_id(data_dir):
    cases = read_evaluation(data_dir)
    cases[1]["id"] = cases[0]["id"]
    write_evaluation(data_dir, cases)
    assert "IDs must be unique" in error_messages(data_dir)


def test_invalid_jsonl_line(data_dir):
    path = data_dir / TRAINING_FILE
    path.write_text(path.read_text(encoding="utf-8") + "{not json}\n", encoding="utf-8")
    assert "invalid JSON" in error_messages(data_dir)


def test_unknown_reference_id(data_dir):
    records = read_training(data_dir)
    records[0]["reference_ids"].append("warranty")
    write_training(data_dir, records)
    assert "reference_id 'warranty' does not exist" in error_messages(data_dir)


def test_unknown_expected_source(data_dir):
    cases = read_evaluation(data_dir)
    cases[0]["expected_sources"] = ["refund"]
    write_evaluation(data_dir, cases)
    assert "expected_source 'refund' does not exist" in error_messages(data_dir)


def test_removed_knowledge_base_source(data_dir):
    (data_dir / "knowledge_base" / "shipping.md").unlink()
    assert "'shipping' does not exist in the knowledge base" in error_messages(data_dir)


def test_answer_cites_source_outside_context(data_dir):
    records = read_training(data_dir)
    records[0]["answer"] += " [shipping]"
    write_training(data_dir, records)
    assert "answer cites [shipping], which is not in reference_ids" in error_messages(data_dir)


def test_answer_without_citation(data_dir):
    records = read_training(data_dir)
    records[0]["answer"] = "Yes, start the refund."
    write_training(data_dir, records)
    assert "answer has no [source-id] citation" in error_messages(data_dir)


def test_context_tag_not_in_reference_ids(data_dir):
    records = read_training(data_dir)
    records[0]["reference_ids"] = ["refunds"]
    write_training(data_dir, records)
    assert "context uses [response-style]" in error_messages(data_dir)


def test_required_term_not_in_expected_source(data_dir):
    cases = read_evaluation(data_dir)
    cases[0]["required_terms"].append("48 hours")
    write_evaluation(data_dir, cases)
    assert "required term '48 hours' does not appear" in error_messages(data_dir)


def test_abstention_label_conflict(data_dir):
    cases = read_evaluation(data_dir)
    cases[0]["should_abstain"] = True
    write_evaluation(data_dir, cases)
    assert "should_abstain is true but expected_sources is not empty" in error_messages(data_dir)


def test_leakage_same_id(data_dir):
    records = read_training(data_dir)
    records[0]["id"] = read_evaluation(data_dir)[0]["id"]
    write_training(data_dir, records)
    assert "evaluation ID is also used in the training data" in error_messages(data_dir)


def test_leakage_copied_question(data_dir):
    records = read_training(data_dir)
    records[0]["question"] = read_evaluation(data_dir)[0]["question"]
    write_training(data_dir, records)
    assert "question is identical to training example" in error_messages(data_dir)


def test_leakage_near_copy_question(data_dir):
    records = read_training(data_dir)
    question = read_evaluation(data_dir)[0]["question"]
    records[0]["question"] = question.replace("Can the customer", "Can a customer")
    write_training(data_dir, records)
    assert "near copy" in error_messages(data_dir)
