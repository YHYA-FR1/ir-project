"""Embedding-based retriever using dense vector similarity."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable, Protocol, runtime_checkable

import numpy as np

import config
from preprocessing.preprocessing_manager import (
    EmbeddingLightProfile,
    EmbeddingTextProfile,
)
from preprocessing.text_preprocessor import EmbeddingTextPreparer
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
        embeddings = model.encode(
            texts,
            batch_size=config.EMBEDDING_ENCODE_BATCH_SIZE,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return np.asarray(embeddings, dtype=float)


class EmbeddingRetriever(BaseRetriever):
    """Retrieve documents using dense embeddings and cosine similarity.

    Text normalization is applied via an injected ``EmbeddingTextProfile``.
    The same profile processes documents at build time and queries at search time.
    """

    model_name = config.MODEL_NAMES["embedding"]

    def __init__(
        self,
        documents: list[Document],
        model_name: str | None = None,
        encoder: TextEncoder | Callable[[list[str]], np.ndarray] | None = None,
        text_profile: EmbeddingTextProfile | None = None,
        text_preparer: Callable[[str], str] | None = None,
        doc_vectors: np.ndarray | None = None,
    ) -> None:
        self._documents = documents
        self._doc_ids = [doc.doc_id for doc in documents]
        if text_profile is not None:
            self._profile = text_profile
        elif text_preparer is not None:
            self._profile = _LegacyPreparerAdapter(text_preparer)
        else:
            self._profile = EmbeddingLightProfile(EmbeddingTextPreparer())
        self._embedding_model_name = model_name or config.EMBEDDING_MODEL_NAME
        self._encoder: TextEncoder | Callable[[list[str]], np.ndarray] | None = encoder
        self._doc_vectors: np.ndarray | None = None
        self._doc_prepare_count = len(documents)

        if doc_vectors is not None:
            self._doc_texts = []
            self._doc_vectors = np.asarray(doc_vectors, dtype=float)
        else:
            self._doc_texts = [self._profile.process_document(doc.text) for doc in documents]
            if self._doc_texts:
                self._doc_vectors = np.asarray(self._encode(self._doc_texts), dtype=float)
            else:
                self._doc_vectors = np.empty((0, 0), dtype=float)

    @property
    def text_profile(self) -> EmbeddingTextProfile:
        return self._profile

    @property
    def doc_prepare_count(self) -> int:
        """Number of documents prepared during index build (diagnostic)."""
        return self._doc_prepare_count

    @property
    def text_preparation_path(self) -> str:
        """Human-readable label for the active text preparation strategy."""
        return self._profile.profile_name

    def _resolve_encoder(self) -> TextEncoder | Callable[[list[str]], np.ndarray]:
        if self._encoder is None:
            self._encoder = _SentenceTransformerEncoder(self._embedding_model_name)
        return self._encoder

    def _encode(self, texts: list[str]) -> np.ndarray:
        encoder = self._resolve_encoder()
        if not texts:
            return np.empty((0, 0), dtype=float)
        if len(texts) == 1:
            return np.asarray(encoder(texts), dtype=float)

        batch_size = config.EMBEDDING_ENCODE_BATCH_SIZE
        if len(texts) <= batch_size:
            return np.asarray(encoder(texts), dtype=float)

        first_batch = np.asarray(encoder(texts[:batch_size]), dtype=float)
        dim = first_batch.shape[1]
        vectors = np.empty((len(texts), dim), dtype=float)
        vectors[:batch_size] = first_batch
        for start in range(batch_size, len(texts), batch_size):
            end = min(start + batch_size, len(texts))
            vectors[start:end] = np.asarray(encoder(texts[start:end]), dtype=float)
        return vectors

    def save(self, path: Path) -> None:
        """Persist document embedding vectors for cache reuse."""
        if self._doc_vectors is None:
            raise ValueError("Cannot save embeddings before vectors are built")

        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path / "vectors.npz", vectors=self._doc_vectors)
        payload = {
            "doc_ids": self._doc_ids,
            "embedding_model_name": self._embedding_model_name,
            "profile_name": self._profile.profile_name,
            "doc_prepare_count": self._doc_prepare_count,
        }
        (path / "embedding_meta.json").write_text(
            json.dumps(payload, indent=2, sort_keys=True),
            encoding="utf-8",
        )

    @classmethod
    def load_cached(
        cls,
        documents: list[Document],
        path: Path,
        *,
        text_profile: EmbeddingTextProfile,
        model_name: str,
        encoder: TextEncoder | Callable[[list[str]], np.ndarray] | None = None,
    ) -> EmbeddingRetriever | None:
        """Load cached vectors when metadata and corpus ids align."""
        path = Path(path)
        vectors_path = path / "vectors.npz"
        meta_path = path / "embedding_meta.json"
        if not vectors_path.is_file() or not meta_path.is_file():
            return None

        payload = json.loads(meta_path.read_text(encoding="utf-8"))
        expected_ids = [doc.doc_id for doc in documents]
        if payload.get("doc_ids") != expected_ids:
            return None
        if payload.get("embedding_model_name") != model_name:
            return None
        if payload.get("profile_name") != text_profile.profile_name:
            return None

        vectors = np.load(vectors_path)["vectors"]
        return cls(
            documents,
            model_name=model_name,
            encoder=encoder,
            text_profile=text_profile,
            doc_vectors=np.asarray(vectors, dtype=float),
        )

    def search(
        self,
        query_text: str,
        top_k: int = 10,
        **kwargs: Any,
    ) -> list[SearchResult]:
        """Search using dense embeddings and similarity."""
        if not self._doc_ids or self._doc_vectors is None or self._doc_vectors.size == 0:
            return []

        prepared_query = self._profile.process_query(query_text)
        query_vector = self._encode([prepared_query])[0]
        similarities = _cosine_similarity(query_vector, self._doc_vectors)
        return _rank_similarities(self._doc_ids, similarities, self.model_name, top_k)


class _LegacyPreparerAdapter:
    """Backward-compatible adapter for tests passing raw callables."""

    def __init__(self, preparer: Callable[[str], str]) -> None:
        self._preparer = preparer

    @property
    def profile_name(self) -> str:
        return "embedding_light"

    def process_document(self, text: str) -> str:
        return self._preparer(text)

    def process_query(self, text: str) -> str:
        return self.process_document(text)
