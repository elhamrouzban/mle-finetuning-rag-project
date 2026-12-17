"""Everything about how text becomes a vector.

Changing the embedding strategy (model, revision, text format, normalization)
happens only in this file and in EmbeddingSettings. The pipeline hashes this
file, so such a change re-runs chunking (token counts use this tokenizer),
embedding, and indexing.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Protocol

import numpy as np

from src.config import EmbeddingSettings, load_embedding_settings

# Text formats. Chunks carry their policy title for topic context; questions
# are embedded as written.
DOCUMENT_FORMAT = "{title}: {text}"
QUERY_FORMAT = "{question}"
NORMALIZE = True  # unit vectors, so cosine similarity = dot product


def document_text(title: str, text: str) -> str:
    """The exact string embedded for a chunk (also used to count its tokens)."""
    return DOCUMENT_FORMAT.format(title=title, text=text)


def query_text(question: str) -> str:
    return QUERY_FORMAT.format(question=question)


@lru_cache(maxsize=2)
def _load_model(name: str, revision: str):
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(name, revision=revision, device="cpu")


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


class Embedder:
    """Wraps the pinned embedding model; loaded once per process."""

    def __init__(self, settings: EmbeddingSettings | None = None) -> None:
        self.settings = settings or load_embedding_settings()
        self.model = _load_model(self.settings.model, self.settings.revision)

    @property
    def dimension(self) -> int:
        return self.model.get_embedding_dimension()

    @property
    def max_length(self) -> int:
        return self.model.max_seq_length

    def token_counter(self) -> HuggingFaceTokenCounter:
        return HuggingFaceTokenCounter(self.model.tokenizer, self.max_length)

    def fingerprint(self) -> dict:
        """Identifies the vector space; an index is only valid for this exact value."""
        return {
            **self.settings.as_dict(),
            "document_format": DOCUMENT_FORMAT,
            "query_format": QUERY_FORMAT,
            "normalize": NORMALIZE,
            "dimension": self.dimension,
        }

    def _encode(self, texts: list[str]) -> np.ndarray:
        return self.model.encode(
            texts,
            batch_size=self.settings.batch_size,
            normalize_embeddings=NORMALIZE,
            convert_to_numpy=True,
            show_progress_bar=False,
        ).astype(np.float32)

    def embed_documents(self, items: list[tuple[str, str]]) -> np.ndarray:
        """Embed (title, text) pairs."""
        return self._encode([document_text(title, text) for title, text in items])

    def embed_query(self, question: str) -> np.ndarray:
        return self._encode([query_text(question)])[0]
