"""Chunk-level vector store for semantic RAG retrieval."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np

from rag.chunking import ChunkRecord

VectorStoreBackend = Literal["numpy", "faiss"]

CHUNKS_FILENAME = "chunks.jsonl"
VECTORS_FILENAME = "vectors.npz"
METADATA_FILENAME = "metadata.json"


@dataclass(frozen=True)
class ChunkHit:
    """One chunk returned by vector similarity search."""

    chunk_id: str
    doc_id: str
    chunk_index: int
    text: str
    title: str
    score: float
    rank: int = 0

    def to_search_result_dict(self) -> dict[str, Any]:
        return {
            "chunk_id": self.chunk_id,
            "doc_id": self.doc_id,
            "chunk_index": self.chunk_index,
            "text": self.text,
            "title": self.title,
            "score": self.score,
            "rank": self.rank,
        }


def _cosine_similarity(query_vector: np.ndarray, doc_vectors: np.ndarray) -> np.ndarray:
    if doc_vectors.size == 0:
        return np.array([], dtype=float)
    query_norm = np.linalg.norm(query_vector)
    doc_norms = np.linalg.norm(doc_vectors, axis=1)
    if query_norm == 0.0:
        return np.zeros(len(doc_vectors), dtype=float)
    safe_doc_norms = np.where(doc_norms == 0.0, 1.0, doc_norms)
    similarities = doc_vectors @ query_vector / (safe_doc_norms * query_norm)
    return np.where(doc_norms == 0.0, 0.0, similarities).astype(float)


class ChunkVectorStore:
    """In-memory chunk index with optional FAISS acceleration."""

    def __init__(self, *, backend: VectorStoreBackend = "numpy") -> None:
        self._backend = backend
        self._records: list[ChunkRecord] = []
        self._vectors: np.ndarray | None = None
        self._faiss_index: Any = None

    @property
    def backend(self) -> VectorStoreBackend:
        return self._backend

    @property
    def chunk_count(self) -> int:
        return len(self._records)

    @property
    def records(self) -> list[ChunkRecord]:
        return list(self._records)

    def is_ready(self) -> bool:
        return bool(self._records) and self._vectors is not None and len(self._vectors) > 0

    def add_chunks(self, records: list[ChunkRecord], vectors: np.ndarray) -> None:
        if not records:
            self._records = []
            self._vectors = np.zeros((0, 0), dtype=np.float32)
            self._faiss_index = None
            return
        if len(records) != len(vectors):
            raise ValueError("records and vectors length mismatch")
        self._records = list(records)
        self._vectors = np.asarray(vectors, dtype=np.float32)
        self._faiss_index = None
        if self._backend == "faiss":
            self._build_faiss_index()

    def search(self, query_vector: np.ndarray, top_k: int) -> list[ChunkHit]:
        if not self.is_ready() or top_k <= 0:
            return []
        if self._backend == "faiss" and self._faiss_index is not None:
            return self._search_faiss(query_vector, top_k)
        return self._search_numpy(query_vector, top_k)

    def _search_numpy(self, query_vector: np.ndarray, top_k: int) -> list[ChunkHit]:
        assert self._vectors is not None
        similarities = _cosine_similarity(
            np.asarray(query_vector, dtype=np.float32),
            self._vectors,
        )
        ranked_indices = sorted(
            range(len(similarities)),
            key=lambda index: (-float(similarities[index]), self._records[index].chunk_id),
        )[:top_k]
        return [
            ChunkHit(
                chunk_id=self._records[index].chunk_id,
                doc_id=self._records[index].doc_id,
                chunk_index=self._records[index].chunk_index,
                text=self._records[index].text,
                title=self._records[index].title,
                score=float(similarities[index]),
                rank=rank,
            )
            for rank, index in enumerate(ranked_indices, start=1)
        ]

    def _build_faiss_index(self) -> None:
        try:
            import faiss
        except ImportError as exc:
            raise RuntimeError(
                "FAISS backend requested but faiss-cpu is not installed."
            ) from exc
        assert self._vectors is not None
        dimension = self._vectors.shape[1]
        index = faiss.IndexFlatIP(dimension)
        index.add(self._vectors.astype(np.float32))
        self._faiss_index = index

    def _search_faiss(self, query_vector: np.ndarray, top_k: int) -> list[ChunkHit]:
        assert self._faiss_index is not None
        query = np.asarray(query_vector, dtype=np.float32).reshape(1, -1)
        scores, indices = self._faiss_index.search(query, min(top_k, len(self._records)))
        hits: list[ChunkHit] = []
        for rank, (score, index) in enumerate(
            zip(scores[0].tolist(), indices[0].tolist(), strict=True),
            start=1,
        ):
            if index < 0:
                continue
            record = self._records[index]
            hits.append(
                ChunkHit(
                    chunk_id=record.chunk_id,
                    doc_id=record.doc_id,
                    chunk_index=record.chunk_index,
                    text=record.text,
                    title=record.title,
                    score=float(score),
                    rank=rank,
                )
            )
        return hits

    def save(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        chunks_path = directory / CHUNKS_FILENAME
        with chunks_path.open("w", encoding="utf-8") as handle:
            for record in self._records:
                handle.write(json.dumps(record.to_dict(), ensure_ascii=False) + "\n")
        if self._vectors is not None:
            np.savez_compressed(directory / VECTORS_FILENAME, vectors=self._vectors)

    @classmethod
    def load(
        cls,
        directory: Path,
        *,
        backend: VectorStoreBackend | None = None,
    ) -> ChunkVectorStore:
        chunks_path = directory / CHUNKS_FILENAME
        vectors_path = directory / VECTORS_FILENAME
        if not chunks_path.exists() or not vectors_path.exists():
            raise FileNotFoundError(f"Chunk vector store not found under {directory}")

        records: list[ChunkRecord] = []
        with chunks_path.open(encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                records.append(ChunkRecord.from_dict(json.loads(line)))

        archive = np.load(vectors_path)
        vectors = np.asarray(archive["vectors"], dtype=np.float32)

        metadata_path = directory / METADATA_FILENAME
        resolved_backend: VectorStoreBackend = "numpy"
        if metadata_path.exists():
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            stored_backend = metadata.get("backend", "numpy")
            if stored_backend in ("numpy", "faiss"):
                resolved_backend = stored_backend

        store = cls(backend=backend or resolved_backend)
        store.add_chunks(records, vectors)
        return store


def write_store_metadata(
    directory: Path,
    *,
    metadata: dict[str, Any],
) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / METADATA_FILENAME
    path.write_text(json.dumps(metadata, indent=2, sort_keys=True), encoding="utf-8")
