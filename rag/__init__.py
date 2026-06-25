"""RAG (Retrieval-Augmented Generation) service layer.

Optional enhancement on top of the existing SearchEngine — does not replace
standard retrieval.  Use ``RAGService`` for answer generation; use
``SearchEngine`` / ``execute_query_search`` for retrieval-only paths.
"""

from rag.models import (
    ChatMessage,
    ChatSession,
    RAGConfig,
    RAGResponse,
    RAGSource,
)
from rag.rag_service import RAGService

__all__ = [
    "ChatMessage",
    "ChatSession",
    "RAGConfig",
    "RAGResponse",
    "RAGService",
    "RAGSource",
]
