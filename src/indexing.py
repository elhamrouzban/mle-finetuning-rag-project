"""Store embedded chunks in a Qdrant collection.

- Qdrant local mode on disk (VECTOR_STORAGE_PATH, default storage/qdrant),
  cosine distance; the collection is recreated on every build.
- Point ID: a UUID derived from chunk_id, so a rebuild gives the same IDs.
- Payload: every Chunk field, so the metadata survives vector storage.
- Index info: next to the storage, a JSON file records the embedding
  fingerprint the vectors were made with. Retrieval refuses an index whose
  fingerprint differs from the current embedding settings.
"""

from __future__ import annotations

import json
import uuid
from pathlib import Path

import numpy as np
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams

from src.config import IndexSettings
from src.ingestion import Chunk

POINT_ID_NAMESPACE = uuid.UUID("6f1c2c0e-8d7a-4f1e-9a51-3f0b6c1d2e7a")


def point_id(chunk_id: str) -> str:
    return str(uuid.uuid5(POINT_ID_NAMESPACE, chunk_id))


def index_info_path(settings: IndexSettings) -> Path | None:
    return Path(f"{settings.storage_path}.index.json") if settings.storage_path else None


def open_client(settings: IndexSettings) -> QdrantClient:
    if not settings.storage_path:
        return QdrantClient(":memory:")
    Path(settings.storage_path).parent.mkdir(parents=True, exist_ok=True)
    return QdrantClient(path=settings.storage_path)


def read_index_info(settings: IndexSettings) -> dict | None:
    path = index_info_path(settings)
    if path is None or not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def build_index(
    chunks: list[Chunk],
    vectors: np.ndarray,
    embedding_fingerprint: dict,
    settings: IndexSettings,
    client: QdrantClient,
) -> dict:
    """(Re)create the collection, store every chunk with its vector, and
    return the index info (also written next to on-disk storage)."""
    if not chunks:
        raise ValueError("No chunks to index")
    if len(chunks) != len(vectors):
        raise ValueError(f"{len(chunks)} chunks but {len(vectors)} vectors")

    name = settings.collection
    if client.collection_exists(name):
        client.delete_collection(name)
    client.create_collection(name, vectors_config=VectorParams(size=vectors.shape[1], distance=Distance.COSINE))
    client.upsert(
        name,
        points=[
            PointStruct(id=point_id(chunk.chunk_id), vector=vector.tolist(), payload=chunk.model_dump())
            for chunk, vector in zip(chunks, vectors, strict=True)
        ],
        wait=True,
    )

    info = {
        "collection": name,
        "points": client.count(name, exact=True).count,
        "dimension": int(vectors.shape[1]),
        "embedding": embedding_fingerprint,
    }
    path = index_info_path(settings)
    if path is not None:
        path.write_text(json.dumps(info, indent=2), encoding="utf-8")
    return info
