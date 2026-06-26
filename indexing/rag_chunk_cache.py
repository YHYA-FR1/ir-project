"""Build, persist, and load RAG chunk vector indexes."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import config
from indexing.index_cache import corpus_fingerprint
from rag.chunk_embedder import ChunkEncoder, create_chunk_encoder
from rag.chunking import ChunkRecord, build_corpus_chunks
from rag.vector_store import ChunkVectorStore, VectorStoreBackend, write_store_metadata
from utils.schemas import Document

CacheStartMode = Literal["cold", "warm"]


@dataclass(frozen=True)
class RAGChunkCacheKey:
    dataset_name: str
    corpus_fingerprint: str
    doc_count: int
    chunk_size: int
    chunk_overlap: int
    embedding_model: str
    vector_store: str
    cache_version: int = config.INDEX_CACHE_VERSION

    def to_metadata(self) -> dict[str, Any]:
        return {
            "dataset_name": self.dataset_name,
            "corpus_fingerprint": self.corpus_fingerprint,
            "doc_count": self.doc_count,
            "chunk_size": self.chunk_size,
            "chunk_overlap": self.chunk_overlap,
            "embedding_model": self.embedding_model,
            "vector_store": self.vector_store,
            "cache_version": self.cache_version,
        }


def _dataset_slug(dataset_name: str) -> str:
    return dataset_name.replace("/", "_").replace("\\", "_")


def cache_directory_for_key(key: RAGChunkCacheKey) -> Path:
    slug = _dataset_slug(key.dataset_name)
    identity = (
        f"{key.corpus_fingerprint}_{key.doc_count}_{key.chunk_size}_"
        f"{key.chunk_overlap}_{key.embedding_model.replace('/', '_')}_"
        f"{key.vector_store}_v{key.cache_version}"
    )
    return config.RAG_CHUNK_INDEX_DIR / slug / identity


def build_rag_chunk_cache_key(
    documents: list[Document],
    *,
    dataset_name: str,
    chunk_size: int | None = None,
    chunk_overlap: int | None = None,
    embedding_model: str | None = None,
    vector_store: str | None = None,
) -> RAGChunkCacheKey:
    rag = config.RAG
    return RAGChunkCacheKey(
        dataset_name=dataset_name,
        corpus_fingerprint=corpus_fingerprint(documents),
        doc_count=len(documents),
        chunk_size=chunk_size or rag.get("chunk_size", config.RAG_CHUNK_SIZE),
        chunk_overlap=chunk_overlap or rag.get("chunk_overlap", config.RAG_CHUNK_OVERLAP),
        embedding_model=embedding_model or rag.get(
            "chunk_embedding_model",
            config.RAG_CHUNK_EMBEDDING_MODEL,
        ),
        vector_store=vector_store or rag.get("vector_store", config.RAG_VECTOR_STORE),
    )


def try_load_rag_chunk_store(
    key: RAGChunkCacheKey,
) -> tuple[ChunkVectorStore | None, CacheStartMode]:
    directory = cache_directory_for_key(key)
    metadata_path = directory / "metadata.json"
    if not metadata_path.exists():
        return None, "cold"
    try:
        stored = json_load(metadata_path)
    except (OSError, ValueError):
        return None, "cold"
    expected = key.to_metadata()
    for field_name, expected_value in expected.items():
        if stored.get(field_name) != expected_value:
            return None, "cold"
    try:
        backend: VectorStoreBackend = (
            "faiss" if key.vector_store == "faiss" else "numpy"
        )
        store = ChunkVectorStore.load(directory, backend=backend)
    except (OSError, ValueError, FileNotFoundError):
        return None, "cold"
    if not store.is_ready():
        return None, "cold"
    return store, "warm"


def json_load(path: Path) -> dict[str, Any]:
    import json

    return json.loads(path.read_text(encoding="utf-8"))


def build_rag_chunk_store(
    documents: list[Document],
    *,
    dataset_name: str,
    chunk_size: int | None = None,
    chunk_overlap: int | None = None,
    embedding_model: str | None = None,
    vector_store: str | None = None,
    encoder: ChunkEncoder | None = None,
    use_hash_encoder: bool = False,
    force_rebuild: bool = False,
) -> tuple[ChunkVectorStore, dict[str, Any]]:
    """Chunk corpus, embed passages, persist vector store, return store + telemetry."""
    key = build_rag_chunk_cache_key(
        documents,
        dataset_name=dataset_name,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        embedding_model=embedding_model,
        vector_store=vector_store,
    )
    if not force_rebuild:
        cached, cache_mode = try_load_rag_chunk_store(key)
        if cached is not None:
            return cached, {
                "cache_mode": cache_mode,
                "chunk_count": cached.chunk_count,
                "doc_count": key.doc_count,
                **key.to_metadata(),
                "cache_path": str(cache_directory_for_key(key)),
            }

    records: list[ChunkRecord] = build_corpus_chunks(
        documents,
        chunk_size=key.chunk_size,
        chunk_overlap=key.chunk_overlap,
    )
    texts = [record.text for record in records]
    embedder = encoder or create_chunk_encoder(
        key.embedding_model,
        use_hash_encoder=use_hash_encoder,
    )
    vectors = embedder.encode(texts)

    backend: VectorStoreBackend = "faiss" if key.vector_store == "faiss" else "numpy"
    store = ChunkVectorStore(backend=backend)
    store.add_chunks(records, vectors)

    directory = cache_directory_for_key(key)
    store.save(directory)
    write_store_metadata(directory, metadata={**key.to_metadata(), "backend": backend})

    return store, {
        "cache_mode": "cold",
        "chunk_count": store.chunk_count,
        "doc_count": key.doc_count,
        **key.to_metadata(),
        "cache_path": str(directory),
    }
