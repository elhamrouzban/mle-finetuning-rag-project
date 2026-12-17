"""Data pipeline: validate -> load -> chunk -> embed -> index -> check.

Each stage writes its output and a manifest to artifacts/pipeline/<stage>/.
The manifest records a hash of everything the stage depends on: its input
files or the previous stage's output, its settings, and its own source code.
A stage runs only when one of those changed (or when forced); otherwise its
saved output is reused. When a stage re-runs but produces the same output,
the stages after it stay up to date.

What changed                        -> stages that run
data/knowledge_base                 -> validate, load, chunk, embed, index, check
data/training only                  -> validate
data/evaluation only                -> validate, check
chunking settings or code           -> chunk, embed, index, check
embedding model / revision          -> chunk (tokenizer), embed, index, check
embedding code or batch settings    -> embed, index, check (if vectors change)
retrieval settings (TOP_K, ...)     -> check

Run:
    uv run python -m src.pipeline                # run what is out of date
    uv run python -m src.pipeline --status       # show what would run
    uv run python -m src.pipeline --from chunk   # force a stage and all after it
    uv run python -m src.pipeline --force        # run everything
"""

from __future__ import annotations

import hashlib
import json
import logging
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

import click
import numpy as np

from src import embeddings, indexing, ingestion, retrieval, retrieval_eval, validate_data
from src.config import (
    ARTIFACTS_DIR,
    DATA_DIR,
    ChunkingSettings,
    EmbeddingSettings,
    IndexSettings,
    RetrievalSettings,
    load_chunking_settings,
    load_embedding_settings,
    load_index_settings,
    load_retrieval_settings,
)
from src.embeddings import Embedder
from src.ingestion import Chunk, Document

STAGES = ("validate", "load", "chunk", "embed", "index", "check")

logger = logging.getLogger(__name__)


class PipelineError(RuntimeError):
    """A stage failed; later stages did not run."""


# ---------------------------------------------------------------------------
# Hashing
# ---------------------------------------------------------------------------


def hash_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def hash_json(value) -> str:
    return hash_bytes(json.dumps(value, sort_keys=True, default=str).encode())


def hash_files(paths: list[Path], root: Path) -> str:
    """Hash file names (relative to root) and contents."""
    digest = hashlib.sha256()
    for path in sorted(paths):
        digest.update(path.relative_to(root).as_posix().encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def hash_code(*modules) -> str:
    return hash_files([Path(m.__file__) for m in modules], Path(modules[0].__file__).parent)


# ---------------------------------------------------------------------------
# Configuration and state
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PipelineConfig:
    data_dir: Path = DATA_DIR
    artifacts_dir: Path = ARTIFACTS_DIR
    chunking: ChunkingSettings = field(default_factory=ChunkingSettings)
    embedding: EmbeddingSettings = field(default_factory=EmbeddingSettings)
    index: IndexSettings = field(default_factory=IndexSettings)
    retrieval: RetrievalSettings = field(default_factory=RetrievalSettings)

    @classmethod
    def from_env(cls) -> PipelineConfig:
        return cls(
            chunking=load_chunking_settings(),
            embedding=load_embedding_settings(),
            index=load_index_settings(),
            retrieval=load_retrieval_settings(),
        )

    @property
    def kb_dir(self) -> Path:
        return self.data_dir / "knowledge_base"

    @property
    def cases_path(self) -> Path:
        return self.data_dir / "evaluation" / "cases.json"

    def stage_dir(self, stage: str) -> Path:
        return self.artifacts_dir / stage


@dataclass
class StageResult:
    stage: str
    status: str  # "ran", "skipped", "pending"
    reason: str
    summary: dict = field(default_factory=dict)


class _Context:
    """Shared state while the pipeline runs: manifests and the embedder."""

    def __init__(self, config: PipelineConfig) -> None:
        self.config = config
        self.manifests: dict[str, dict] = {}
        self._embedder: Embedder | None = None

    @property
    def embedder(self) -> Embedder:
        if self._embedder is None:
            self._embedder = Embedder(self.config.embedding)
        return self._embedder

    def output_hash(self, stage: str) -> str:
        return self.manifests[stage]["output_hash"]


def read_manifest(config: PipelineConfig, stage: str) -> dict | None:
    path = config.stage_dir(stage) / "manifest.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def _write_manifest(config: PipelineConfig, stage: str, inputs: dict, output_hash: str, summary: dict) -> dict:
    manifest = {
        "stage": stage,
        "fingerprint": hash_json(inputs),
        "inputs": inputs,
        "output_hash": output_hash,
        "summary": summary,
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
    }
    directory = config.stage_dir(stage)
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


# ---------------------------------------------------------------------------
# Stages
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Stage:
    name: str
    inputs: Callable[[_Context], dict]  # what the stage depends on (hashed)
    run: Callable[[_Context], tuple[str, dict]]  # returns (output_hash, summary)
    outputs: Callable[[PipelineConfig], list[Path]]  # files that must exist to reuse it


def _data_files(config: PipelineConfig) -> list[Path]:
    return [p for p in config.data_dir.rglob("*") if p.is_file() and not p.name.startswith(".")]


# validate ------------------------------------------------------------------


def _validate_inputs(ctx: _Context) -> dict:
    return {"data": hash_files(_data_files(ctx.config), ctx.config.data_dir), "code": hash_code(validate_data)}


def _validate_run(ctx: _Context) -> tuple[str, dict]:
    report = validate_data.validate_all(ctx.config.data_dir)
    if report.errors:
        details = "\n".join(str(issue) for issue in report.errors)
        raise PipelineError(f"Data validation failed:\n{details}")
    summary = {**report.counts, "warnings": len(report.warnings)}
    path = ctx.config.stage_dir("validate") / "report.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({**summary, "issues": [str(i) for i in report.issues]}, indent=2), encoding="utf-8")
    return hash_json(summary), summary


# load ----------------------------------------------------------------------


def _load_inputs(ctx: _Context) -> dict:
    return {
        "knowledge_base": hash_files(list(ctx.config.kb_dir.glob("*.md")), ctx.config.kb_dir),
        "code": hash_code(ingestion),
    }


def _load_run(ctx: _Context) -> tuple[str, dict]:
    documents = ingestion.load_documents(ctx.config.kb_dir, data_dir=None)  # validated by the previous stage
    text = json.dumps([d.model_dump() for d in documents], indent=2, ensure_ascii=False)
    (ctx.config.stage_dir("load") / "documents.json").parent.mkdir(parents=True, exist_ok=True)
    (ctx.config.stage_dir("load") / "documents.json").write_text(text, encoding="utf-8")
    return hash_bytes(text.encode()), {
        "documents": len(documents),
        "paragraphs": sum(len(d.paragraphs) for d in documents),
    }


# chunk ---------------------------------------------------------------------


def _chunk_inputs(ctx: _Context) -> dict:
    return {
        "documents": ctx.output_hash("load"),
        "settings": ctx.config.chunking.as_dict(),
        "tokenizer": {"model": ctx.config.embedding.model, "revision": ctx.config.embedding.revision},
        "code": hash_code(ingestion, embeddings),
    }


def _chunk_run(ctx: _Context) -> tuple[str, dict]:
    raw = json.loads((ctx.config.stage_dir("load") / "documents.json").read_text(encoding="utf-8"))
    documents = [Document(**d) for d in raw]
    chunks = ingestion.build_chunks(documents, ctx.embedder.token_counter(), ctx.config.chunking)
    text = "".join(json.dumps(c.model_dump(), ensure_ascii=False) + "\n" for c in chunks)
    path = ctx.config.stage_dir("chunk") / "chunks.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return hash_bytes(text.encode()), {
        "chunks": len(chunks),
        "sources": len({c.source_id for c in chunks}),
        "split_paragraphs": len({(c.source_id, c.paragraph_index) for c in chunks if c.part_count > 1}),
        "max_tokens": max(c.token_count for c in chunks),
    }


def read_chunks(config: PipelineConfig) -> list[Chunk]:
    lines = (config.stage_dir("chunk") / "chunks.jsonl").read_text(encoding="utf-8").splitlines()
    return [Chunk(**json.loads(line)) for line in lines if line.strip()]


# embed ---------------------------------------------------------------------


def _embed_inputs(ctx: _Context) -> dict:
    return {
        "chunks": ctx.output_hash("chunk"),
        "settings": ctx.config.embedding.as_dict(),
        "code": hash_code(embeddings),
    }


def _embed_run(ctx: _Context) -> tuple[str, dict]:
    chunks = read_chunks(ctx.config)
    vectors = ctx.embedder.embed_documents([(c.title, c.text) for c in chunks])
    directory = ctx.config.stage_dir("embed")
    directory.mkdir(parents=True, exist_ok=True)
    np.save(directory / "embeddings.npy", vectors)
    (directory / "chunk_ids.json").write_text(json.dumps([c.chunk_id for c in chunks]), encoding="utf-8")
    (directory / "fingerprint.json").write_text(json.dumps(ctx.embedder.fingerprint(), indent=2), encoding="utf-8")
    return hash_bytes(vectors.tobytes() + json.dumps(ctx.embedder.fingerprint()).encode()), {
        "vectors": int(vectors.shape[0]),
        "dimension": int(vectors.shape[1]),
        "model": ctx.config.embedding.model,
    }


# index ---------------------------------------------------------------------


def _index_inputs(ctx: _Context) -> dict:
    return {
        "chunks": ctx.output_hash("chunk"),
        "embeddings": ctx.output_hash("embed"),
        "settings": ctx.config.index.as_dict(),
        "code": hash_code(indexing),
    }


def _index_run(ctx: _Context) -> tuple[str, dict]:
    directory = ctx.config.stage_dir("embed")
    chunks = read_chunks(ctx.config)
    vectors = np.load(directory / "embeddings.npy")
    if json.loads((directory / "chunk_ids.json").read_text()) != [c.chunk_id for c in chunks]:
        raise PipelineError("Embeddings do not match the current chunks; run with --from embed")
    fingerprint = json.loads((directory / "fingerprint.json").read_text())
    client = indexing.open_client(ctx.config.index)
    try:
        info = indexing.build_index(chunks, vectors, fingerprint, ctx.config.index, client)
    finally:
        client.close()
    return hash_json(info), {"points": info["points"], "collection": info["collection"]}


def _index_outputs(config: PipelineConfig) -> list[Path]:
    info = indexing.index_info_path(config.index)
    return [info, Path(config.index.storage_path)] if info else []


# check ---------------------------------------------------------------------


CHECK_METRICS = ("hit@1", "recall@3", "mrr", "terms@3")  # shown in the summary, watched for regressions


def _check_inputs(ctx: _Context) -> dict:
    return {
        "index": ctx.output_hash("index"),
        "cases": hash_files([ctx.config.cases_path], ctx.config.data_dir),
        "settings": ctx.config.retrieval.as_dict(),
        "code": hash_code(retrieval, retrieval_eval),
    }


def _check_run(ctx: _Context) -> tuple[str, dict]:
    previous = read_manifest(ctx.config, "check")
    retriever = retrieval.PolicyRetriever.open(ctx.config.retrieval, ctx.config.index, ctx.embedder)
    try:
        report = retrieval_eval.evaluate(retriever, ctx.config.cases_path)
    finally:
        retriever.close()
    path = ctx.config.stage_dir("check") / "report.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    ranking, abstention = report["summary"]["ranking"], report["summary"]["abstention"]
    summary = {
        **{name: ranking[name] for name in CHECK_METRICS if name in ranking},
        "decision_correct": f"{abstention['decision_correct']}/{abstention['total_cases']}",
        "lowest_supported_top1": abstention["lowest_supported_top1"],
        "highest_unsupported_top1": abstention["highest_unsupported_top1"],
    }
    if previous:
        before_summary = previous["summary"]
        for key in (*CHECK_METRICS, "decision_correct"):
            before, now = before_summary.get(key), summary.get(key)
            if before is None or now is None:
                continue
            worse = (
                int(now.split("/")[0]) < int(before.split("/")[0]) if isinstance(now, str) else now < before
            )
            if worse:
                logger.warning("Retrieval got worse: %s %s -> %s", key, before, now)
                summary.setdefault("regressions", []).append(f"{key}: {before} -> {now}")
    return hash_json(report), summary


PIPELINE: tuple[Stage, ...] = (
    Stage("validate", _validate_inputs, _validate_run, lambda c: [c.stage_dir("validate") / "report.json"]),
    Stage("load", _load_inputs, _load_run, lambda c: [c.stage_dir("load") / "documents.json"]),
    Stage("chunk", _chunk_inputs, _chunk_run, lambda c: [c.stage_dir("chunk") / "chunks.jsonl"]),
    Stage(
        "embed",
        _embed_inputs,
        _embed_run,
        lambda c: [c.stage_dir("embed") / n for n in ("embeddings.npy", "chunk_ids.json", "fingerprint.json")],
    ),
    Stage("index", _index_inputs, _index_run, _index_outputs),
    Stage("check", _check_inputs, _check_run, lambda c: [c.stage_dir("check") / "report.json"]),
)


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------


def _reason(stage: Stage, manifest: dict | None, inputs: dict, forced: bool, outputs_exist: bool) -> str | None:
    """Why the stage must run, or None when its saved output is up to date."""
    if forced:
        return "forced"
    if manifest is None:
        return "no previous run"
    if not outputs_exist:
        return "output missing"
    if manifest["fingerprint"] != hash_json(inputs):
        changed = sorted(k for k in inputs if manifest.get("inputs", {}).get(k) != inputs[k])
        return "changed: " + ", ".join(changed or ["inputs"])
    return None


def run_pipeline(
    config: PipelineConfig | None = None,
    from_stage: str | None = None,
    force: bool = False,
    dry_run: bool = False,
) -> list[StageResult]:
    """Run every out-of-date stage in order; with dry_run, only report."""
    config = config or PipelineConfig.from_env()
    if from_stage is not None and from_stage not in STAGES:
        raise ValueError(f"Unknown stage {from_stage!r}; choose from {', '.join(STAGES)}")
    forced = set(STAGES if force else STAGES[STAGES.index(from_stage) :] if from_stage else ())

    ctx = _Context(config)
    results: list[StageResult] = []
    for stage in PIPELINE:
        if dry_run and any(r.status == "pending" for r in results):
            results.append(StageResult(stage.name, "pending", "after an earlier stage runs, if its output changes"))
            continue

        inputs = stage.inputs(ctx)
        manifest = read_manifest(config, stage.name)
        outputs_exist = all(p.exists() for p in stage.outputs(config))
        reason = _reason(stage, manifest, inputs, stage.name in forced, outputs_exist)

        if reason is None:
            ctx.manifests[stage.name] = manifest
            results.append(StageResult(stage.name, "skipped", "up to date", manifest["summary"]))
        elif dry_run:
            results.append(StageResult(stage.name, "pending", reason))
        else:
            logger.info("Running %s (%s)...", stage.name, reason)
            output_hash, summary = stage.run(ctx)
            ctx.manifests[stage.name] = _write_manifest(config, stage.name, inputs, output_hash, summary)
            results.append(StageResult(stage.name, "ran", reason, summary))
    return results


@click.command()
@click.option("--from", "from_stage", type=click.Choice(STAGES), help="Force this stage and every stage after it.")
@click.option("--force", is_flag=True, help="Run every stage.")
@click.option("--status", is_flag=True, help="Only show which stages are out of date.")
def main(from_stage: str | None, force: bool, status: bool) -> None:
    """Run the data pipeline: validate, load, chunk, embed, index, check."""
    logging.basicConfig(level=logging.WARNING, format="%(message)s")
    logger.setLevel(logging.INFO)
    ingestion.logger.setLevel(logging.INFO)
    try:
        results = run_pipeline(from_stage=from_stage, force=force, dry_run=status)
    except PipelineError as exc:
        raise click.ClickException(str(exc)) from exc

    symbols = {"ran": "RAN ", "skipped": "OK  ", "pending": "TODO"}
    click.echo()
    for r in results:
        details = ", ".join(f"{k}={v}" for k, v in r.summary.items()) if r.summary else ""
        click.echo(f"{symbols[r.status]} {r.stage:<9} {r.reason:<40} {details}")
    if status:
        pending = [r.stage for r in results if r.status == "pending"]
        click.echo("\nEverything is up to date." if not pending else f"\nWould run: {', '.join(pending)}")


if __name__ == "__main__":
    main()
