"""Frozen ranker interface for the ranking service layer.

FROZEN CONTRACT — every ranker must implement:

    rank(results: list[SearchResult], **kwargs) -> list[SearchResult]
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Protocol, runtime_checkable

from utils.schemas import SearchResult


@runtime_checkable
class Ranker(Protocol):
    """Structural contract for ranking retrieved results."""

    def rank(
        self,
        results: list[SearchResult],
        **kwargs: Any,
    ) -> list[SearchResult]:
        """Return results ordered by relevance with stable ranks assigned."""
        ...


class BaseRanker(ABC):
    """Abstract base class that enforces the frozen ranker contract.

    Rankers normalize retrieval output into a final ordered list of
    SearchResult objects. They must not mutate input data in place.
    """

    @abstractmethod
    def rank(
        self,
        results: list[SearchResult],
        **kwargs: Any,
    ) -> list[SearchResult]:
        """Sort results and assign stable rank values starting at 1."""
        raise NotImplementedError
