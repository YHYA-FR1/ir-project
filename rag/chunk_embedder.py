"""Encode chunk texts into dense vectors for semantic retrieval."""

from __future__ import annotations

from typing import Any, Protocol, runtime_checkable

import numpy as np

import config


@runtime_checkable
class ChunkEncoder(Protocol):
    """Callable that encodes a batch of texts into a 2-D embedding matrix."""

    def encode(self, texts: list[str]) -> np.ndarray:
        ...


class _SentenceTransformerChunkEncoder:
    """Lazy wrapper around sentence-transformers."""

    def __init__(self, model_name: str) -> None:
        self._model_name = model_name
        self._model: Any = None

    def _ensure_model(self) -> Any:
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self._model_name)
        return self._model

    def encode(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, 0), dtype=np.float32)
        model = self._ensure_model()
        vectors = model.encode(
            texts,
            batch_size=config.EMBEDDING_ENCODE_BATCH_SIZE,
            show_progress_bar=False,
            convert_to_numpy=True,
            normalize_embeddings=True,
        )
        return np.asarray(vectors, dtype=np.float32)


class _HashChunkEncoder:
    """Deterministic lightweight encoder for tests (no model download)."""

    def encode(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, 8), dtype=np.float32)
        rows: list[np.ndarray] = []
        for text in texts:
            seed = abs(hash(text)) % (2**32)
            rng = np.random.default_rng(seed)
            vector = rng.standard_normal(8).astype(np.float32)
            norm = np.linalg.norm(vector)
            if norm > 0:
                vector /= norm
            rows.append(vector)
        return np.vstack(rows)


def create_chunk_encoder(
    model_name: str | None = None,
    *,
    use_hash_encoder: bool = False,
) -> ChunkEncoder:
    if use_hash_encoder:
        return _HashChunkEncoder()
    name = model_name or config.RAG.get(
        "chunk_embedding_model",
        config.EMBEDDING_MODEL_NAME,
    )
    return _SentenceTransformerChunkEncoder(name)


def encode_query(encoder: ChunkEncoder, query_text: str) -> np.ndarray:
    matrix = encoder.encode([query_text.strip()])
    if matrix.size == 0:
        return np.zeros(0, dtype=np.float32)
    return matrix[0]
