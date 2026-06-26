"""Semantic retrieval over pre-indexed document chunks."""

from __future__ import annotations

from rag.chunk_embedder import ChunkEncoder, create_chunk_encoder, encode_query
from rag.vector_store import ChunkHit, ChunkVectorStore


class ChunkRetriever:
    """Search the chunk vector store with query embeddings."""

    def __init__(
        self,
        store: ChunkVectorStore,
        encoder: ChunkEncoder | None = None,
    ) -> None:
        if not store.is_ready():
            raise ValueError("ChunkVectorStore is empty — build the RAG chunk index first.")
        self._store = store
        self._encoder = encoder or create_chunk_encoder()

    @property
    def store(self) -> ChunkVectorStore:
        return self._store

    @property
    def chunk_count(self) -> int:
        return self._store.chunk_count

    def search(self, query_text: str, top_k: int) -> list[ChunkHit]:
        question = query_text.strip()
        if not question or top_k <= 0:
            return []
        query_vector = encode_query(self._encoder, question)
        return self._store.search(query_vector, top_k)
