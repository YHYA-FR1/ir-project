"""Pluggable enhancement hooks for baseline vs enhanced benchmark conditions.

The benchmark runner does not hardcode any specific extra feature.
Register providers here; when none are available, enhanced mode reports
that fact and produces comparable baseline metrics.
"""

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
    """RAG-based enhancement — active only when RAGService is implemented."""

    @property
    def name(self) -> str:
        return "rag"

    def is_available(self) -> bool:
        try:
            from extra_features.rag.rag_service import RAGService

            service = RAGService()
            # Probe without running full pipeline; stub raises NotImplementedError.
            service.retrieve("availability probe", top_k=1)
            return True
        except NotImplementedError:
            return False
        except Exception:
            return False

    def enhance_query(self, query: Query) -> Query:
        if not self.is_available():
            return query
        # Future: RAG query rewriting / expansion hooks in here.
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
