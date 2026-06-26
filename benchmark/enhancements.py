"""RAG enhancement provider for benchmark enhanced conditions."""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from utils.schemas import Query


@runtime_checkable
class EnhancementProvider(Protocol):
    """Optional post-core enhancement applied before retrieval."""

    @property
    def name(self) -> str:
        """Human-readable enhancement label."""
        ...

    def is_available(self) -> bool:
        """Return True when this enhancement can be applied."""
        ...

    def enhance_query(self, query: Query) -> Query:
        """Transform a query using the extra feature (if available)."""
        ...


class RAGEnhancementProvider:
    """RAG-based enhancement — active when the RAG service layer is implemented."""

    @property
    def name(self) -> str:
        return "rag"

    def is_available(self) -> bool:
        try:
            from rag.llm_provider import MockLLMProvider
            from rag.rag_service import RAGService

            return (
                hasattr(RAGService, "answer")
                and MockLLMProvider().is_available()
            )
        except Exception:
            return False

    def enhance_query(self, query: Query) -> Query:
        if not self.is_available():
            return query
        # RAG generation is post-retrieval; query rewriting hooks may be added later.
        return query


def get_registered_providers() -> list[EnhancementProvider]:
    """Return all known enhancement providers (extensible list)."""
    return [RAGEnhancementProvider()]


def get_available_enhancements() -> list[EnhancementProvider]:
    """Return providers that are currently operational."""
    return [p for p in get_registered_providers() if p.is_available()]


def apply_enhancements(query: Query, providers: list[EnhancementProvider]) -> Query:
    """Apply each available enhancement in registration order."""
    current = query
    for provider in providers:
        current = provider.enhance_query(current)
    return current
