"""Embedding-based retriever using dense vector similarity."""

from __future__ import annotations

from typing import Any, Callable, Protocol, runtime_checkable

import numpy as np

import config
from retrieval.base import BaseRetriever
from utils.schemas import Document, SearchResult


@runtime_checkable
class TextEncoder(Protocol):
    """Callable that encodes a batch of texts into a 2-D embedding matrix."""

    def __call__(self, texts: list[str]) -> np.ndarray:
        ...


def _cosine_similarity(query_vector: np.ndarray, doc_vectors: np.ndarray) -> np.ndarray:
    """Compute cosine similarity between one query vector and document vectors."""
    if doc_vectors.size == 0:
        return np.array([], dtype=float)

    query_norm = np.linalg.norm(query_vector)
    doc_norms = np.linalg.norm(doc_vectors, axis=1)

    if query_norm == 0.0:
        return np.zeros(len(doc_vectors), dtype=float)

    safe_doc_norms = np.where(doc_norms == 0.0, 1.0, doc_norms)
    similarities = doc_vectors @ query_vector / (safe_doc_norms * query_norm)
    similarities = np.where(doc_norms == 0.0, 0.0, similarities)
    return similarities.astype(float)


def _rank_similarities(
    doc_ids: list[str],
    similarities: np.ndarray,
    model_name: str,
    top_k: int,
) -> list[SearchResult]:
    """Convert similarity scores into ranked SearchResult objects."""
    if not doc_ids or top_k <= 0:
        return []

    ranked_indices = sorted(
        range(len(doc_ids)),
        key=lambda index: (-float(similarities[index]), doc_ids[index]),
    )[:top_k]

    return [
        SearchResult(
            doc_id=doc_ids[index],
            score=float(similarities[index]),
            rank=rank,
            model=model_name,
        )
        for rank, index in enumerate(ranked_indices, start=1)
    ]


class _SentenceTransformerEncoder:
    """Lazy wrapper around sentence-transformers to avoid import-time work."""

    def __init__(self, model_name: str) -> None:
        self._model_name = model_name
        self._model: Any = None

    def _ensure_model(self) -> Any:
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self._model_name)
        return self._model

    def __call__(self, texts: list[str]) -> np.ndarray:
        model = self._ensure_model()
        embeddings = model.encode(texts, convert_to_numpy=True, show_progress_bar=False)
        return np.asarray(embeddings, dtype=float)


class EmbeddingRetriever(BaseRetriever):
    """Retrieve documents using dense embeddings and cosine similarity."""

    model_name = config.MODEL_NAMES["embedding"]

    def __init__(
        self,
        documents: list[Document],
        model_name: str | None = None,
        encoder: TextEncoder | Callable[[list[str]], np.ndarray] | None = None,
    ) -> None:
        self._documents = documents
        self._doc_ids = [doc.doc_id for doc in documents]
        self._doc_texts = [doc.text for doc in documents]
        self._embedding_model_name = model_name or config.EMBEDDING_MODEL_NAME
        self._encoder: TextEncoder | Callable[[list[str]], np.ndarray] | None = encoder
        self._doc_vectors: np.ndarray | None = None

        if self._doc_texts:
            self._doc_vectors = np.asarray(self._encode(self._doc_texts), dtype=float)
        else:
            self._doc_vectors = np.empty((0, 0), dtype=float)

    def _resolve_encoder(self) -> TextEncoder | Callable[[list[str]], np.ndarray]:
        if self._encoder is None:
            self._encoder = _SentenceTransformerEncoder(self._embedding_model_name)
        return self._encoder

    def _encode(self, texts: list[str]) -> np.ndarray:
        encoder = self._resolve_encoder()
        return np.asarray(encoder(texts), dtype=float)

    def search(
        self,
        query_text: str,
        top_k: int = 10,
        **kwargs: Any,
    ) -> list[SearchResult]:
        """Search using dense embeddings and similarity."""
        if not self._doc_ids or self._doc_vectors is None or self._doc_vectors.size == 0:
            return []

        query_vector = self._encode([query_text])[0]
        similarities = _cosine_similarity(query_vector, self._doc_vectors)
        return _rank_similarities(self._doc_ids, similarities, self.model_name, top_k)
