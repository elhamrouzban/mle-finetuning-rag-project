"""Project settings read from environment variables (.env) with pinned defaults."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
KNOWLEDGE_BASE_DIR = DATA_DIR / "knowledge_base"

DEFAULT_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
# Pinned Hugging Face commit, so every run uses the same tokenizer and weights.
DEFAULT_EMBEDDING_REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"

# all-MiniLM-L6-v2 accepts 256 tokens but was trained on 128-token inputs,
# so 128 is the quality limit for one chunk (title + overlap + new text).
DEFAULT_MAX_CHUNK_TOKENS = 128
DEFAULT_CHUNK_OVERLAP_TOKENS = 32

# Style rules are given to the model in the prompt, not retrieved as policy
# evidence, so they cannot be the nearest match for an unsupported question.
DEFAULT_EXCLUDED_SOURCES = ("response-style",)


def _env_int(name: str, default: int) -> int:
    value = os.getenv(name, "").strip()
    if not value:
        return default
    try:
        return int(value)
    except ValueError as exc:
        raise ValueError(f"{name} must be an integer, got {value!r}") from exc


def _env_str(name: str, default: str) -> str:
    return os.getenv(name, "").strip() or default


@dataclass(frozen=True)
class ChunkingSettings:
    embedding_model: str = DEFAULT_EMBEDDING_MODEL
    embedding_revision: str = DEFAULT_EMBEDDING_REVISION
    max_chunk_tokens: int = DEFAULT_MAX_CHUNK_TOKENS
    chunk_overlap_tokens: int = DEFAULT_CHUNK_OVERLAP_TOKENS
    excluded_sources: tuple[str, ...] = DEFAULT_EXCLUDED_SOURCES

    def __post_init__(self) -> None:
        if self.max_chunk_tokens < 16:
            raise ValueError("MAX_CHUNK_TOKENS must be at least 16")
        if not 0 <= self.chunk_overlap_tokens <= self.max_chunk_tokens // 2:
            raise ValueError("CHUNK_OVERLAP_TOKENS must be between 0 and half of MAX_CHUNK_TOKENS")


def load_chunking_settings() -> ChunkingSettings:
    load_dotenv(PROJECT_ROOT / ".env")
    model = _env_str("EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL)
    # The pinned revision belongs to the default model only.
    default_revision = DEFAULT_EMBEDDING_REVISION if model == DEFAULT_EMBEDDING_MODEL else "main"
    excluded = os.getenv("EXCLUDED_SOURCES")
    return ChunkingSettings(
        embedding_model=model,
        embedding_revision=_env_str("EMBEDDING_REVISION", default_revision),
        max_chunk_tokens=_env_int("MAX_CHUNK_TOKENS", DEFAULT_MAX_CHUNK_TOKENS),
        chunk_overlap_tokens=_env_int("CHUNK_OVERLAP_TOKENS", DEFAULT_CHUNK_OVERLAP_TOKENS),
        excluded_sources=(
            DEFAULT_EXCLUDED_SOURCES
            if excluded is None
            else tuple(s.strip() for s in excluded.split(",") if s.strip())
        ),
    )


# ---------------------------------------------------------------------------
# Retrieval
# ---------------------------------------------------------------------------

DEFAULT_TOP_K = 3
# Minimum cosine similarity for a chunk to count as evidence; below it the
# system abstains. See the threshold analysis in `python -m src.retrieval --cases`.
DEFAULT_MIN_SCORE = 0.30
DEFAULT_COLLECTION = "northstar-policies"


@dataclass(frozen=True)
class RetrievalSettings:
    embedding_model: str = DEFAULT_EMBEDDING_MODEL
    embedding_revision: str = DEFAULT_EMBEDDING_REVISION
    top_k: int = DEFAULT_TOP_K
    min_score: float = DEFAULT_MIN_SCORE
    collection: str = DEFAULT_COLLECTION
    storage_path: str | None = None  # None = in-memory Qdrant

    def __post_init__(self) -> None:
        if self.top_k < 1:
            raise ValueError("TOP_K must be at least 1")
        if not -1.0 <= self.min_score <= 1.0:
            raise ValueError("MIN_SCORE must be a cosine similarity between -1 and 1")


def _env_float(name: str, default: float) -> float:
    value = os.getenv(name, "").strip()
    if not value:
        return default
    try:
        return float(value)
    except ValueError as exc:
        raise ValueError(f"{name} must be a number, got {value!r}") from exc


def load_retrieval_settings() -> RetrievalSettings:
    load_dotenv(PROJECT_ROOT / ".env")
    chunking = load_chunking_settings()
    storage = os.getenv("VECTOR_STORAGE_PATH", "").strip()
    return RetrievalSettings(
        embedding_model=chunking.embedding_model,
        embedding_revision=chunking.embedding_revision,
        top_k=_env_int("TOP_K", DEFAULT_TOP_K),
        min_score=_env_float("MIN_SCORE", DEFAULT_MIN_SCORE),
        storage_path=str(PROJECT_ROOT / storage) if storage and not Path(storage).is_absolute() else storage or None,
    )
