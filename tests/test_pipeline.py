"""The pipeline runs only the stages whose inputs changed."""

import json
import shutil
from dataclasses import replace
from pathlib import Path

import pytest

from src.config import DATA_DIR, ChunkingSettings, IndexSettings, RetrievalSettings
from src.pipeline import STAGES, PipelineConfig, PipelineError, read_manifest, run_pipeline
from src.retrieval import PolicyRetriever


def ran(results) -> list[str]:
    return [r.stage for r in results if r.status == "ran"]


@pytest.fixture
def config(tmp_path: Path) -> PipelineConfig:
    data_dir = tmp_path / "data"
    shutil.copytree(DATA_DIR, data_dir)
    config = PipelineConfig(
        data_dir=data_dir,
        artifacts_dir=tmp_path / "artifacts",
        index=IndexSettings(storage_path=str(tmp_path / "storage" / "qdrant")),
    )
    assert ran(run_pipeline(config)) == list(STAGES)
    return config


def test_second_run_skips_everything(config):
    results = run_pipeline(config)
    assert ran(results) == []
    assert all(r.reason == "up to date" for r in results)


def test_index_is_usable_by_retrieval(config):
    retriever = PolicyRetriever.open(config.retrieval, config.index)
    assert retriever.search("What is the usual standard shipping time?").source_ids[0] == "shipping"
    retriever.close()
    report = json.loads((config.stage_dir("check") / "report.json").read_text())
    assert report["summary"]["ranking"]["hit@3"] == 1.0
    assert read_manifest(config, "check")["summary"]["mrr"] == 1.0


def test_knowledge_base_change_runs_everything(config):
    path = config.kb_dir / "shipping.md"
    path.write_text(path.read_text() + "\nInternational shipping usually takes seven to ten business days.\n")
    results = run_pipeline(config)
    assert ran(results) == list(STAGES)
    assert results[1].reason == "changed: knowledge_base"
    assert read_manifest(config, "index")["summary"]["points"] == 14


def test_chunking_change_starts_at_chunk(config):
    split = replace(config, chunking=ChunkingSettings(max_chunk_tokens=32, chunk_overlap_tokens=8))
    results = run_pipeline(split)
    assert ran(results) == ["chunk", "embed", "index", "check"]
    assert results[2].reason == "changed: settings"
    assert read_manifest(split, "chunk")["summary"]["split_paragraphs"] > 0


def test_chunking_change_with_same_chunks_stops_early(config):
    # A higher limit re-chunks, but every paragraph already fits: same chunks,
    # so embedding and indexing are not repeated.
    results = run_pipeline(replace(config, chunking=ChunkingSettings(max_chunk_tokens=200)))
    assert ran(results) == ["chunk"]


def test_evaluation_change_runs_validate_and_check(config):
    cases = json.loads(config.cases_path.read_text())
    cases[-1]["question"] = "Can I book a bicycle parking space near the office?"
    config.cases_path.write_text(json.dumps(cases, indent=2))
    assert ran(run_pipeline(config)) == ["validate", "check"]


def test_training_change_runs_only_validate(config):
    path = config.data_dir / "training" / "instruction_examples.jsonl"
    path.write_text(path.read_text().replace("Draft the reply.", "Write the reply.", 1))
    assert ran(run_pipeline(config)) == ["validate"]


def test_retrieval_setting_change_runs_only_check(config):
    results = run_pipeline(replace(config, retrieval=RetrievalSettings(min_score=0.6)))
    assert ran(results) == ["check"]


def test_from_stage_forces_it_and_later_stages(config):
    assert ran(run_pipeline(config, from_stage="embed")) == ["embed", "index", "check"]


def test_missing_output_is_rebuilt(config):
    shutil.rmtree(Path(config.index.storage_path))
    results = run_pipeline(config)
    # The rebuilt index is identical, so the check stage stays up to date.
    assert ran(results) == ["index"] and results[4].reason == "output missing"


def test_status_does_not_run_anything(config):
    changed = replace(config, retrieval=RetrievalSettings(top_k=5))
    results = run_pipeline(changed, dry_run=True)
    assert [r.stage for r in results if r.status == "pending"] == ["check"]
    assert ran(run_pipeline(changed)) == ["check"]


def test_invalid_data_stops_the_pipeline(config):
    (config.kb_dir / "refunds.md").unlink()
    before = read_manifest(config, "load")
    with pytest.raises(PipelineError, match="validation failed"):
        run_pipeline(config)
    assert read_manifest(config, "load") == before
