"""Frozen retriever interface for all retrieval models.

FROZEN DAY-1 CONTRACT — every retriever must implement:

    search(query_text: str, top_k: int = 10, **kwargs) -> list[SearchResult]
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Protocol, runtime_checkable

from utils.schemas import SearchResult


@runtime_checkable
class Retriever(Protocol):
    """Structural contract that all retrievers must satisfy."""

    model_name: str

    def search(
        self,
        query_text: str,
        top_k: int = 10,
        **kwargs: Any,
    ) -> list[SearchResult]:
        """Search the index and return ranked results."""
        ...


class BaseRetriever(ABC):
    """Abstract base class that enforces the frozen retriever contract.

    Every retriever exposes a single search entry point and returns a
    ranked list of SearchResult objects. Implementations must set
    `model_name` to identify the retrieval model in results.
    """

    model_name: str

    @abstractmethod
    def search(
        self,
        query_text: str,
        top_k: int = 10,
        **kwargs: Any,
    ) -> list[SearchResult]:
        """Search the index and return ranked results.

        Args:
            query_text: Raw or preprocessed query string.
            top_k: Maximum number of results to return.
            **kwargs: Model-specific parameters (e.g. BM25 k1, b).

        Returns:
            Ranked list of SearchResult ordered by descending score.
        """
        raise NotImplementedError
