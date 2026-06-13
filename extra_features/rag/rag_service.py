"""RAG service stub — owned by extra_features/rag/."""

from __future__ import annotations

from utils.schemas import Document, SearchResult


class RAGService:
    """Stub RAG service. Must remain independently testable."""

    def retrieve(self, query_text: str, top_k: int = 10) -> list[SearchResult]:
        """Retrieve relevant documents for the query."""
        raise NotImplementedError("RAG retrieval is not implemented yet.")

    def generate(self, query_text: str, context_documents: list[Document]) -> str:
        """Generate an answer grounded in retrieved documents."""
        raise NotImplementedError("RAG generation is not implemented yet.")

    def answer(self, query_text: str, top_k: int = 10) -> str:
        """End-to-end RAG: retrieve then generate."""
        raise NotImplementedError("RAG answer pipeline is not implemented yet.")
