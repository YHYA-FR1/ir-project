"""Ranking orchestration service — single entry point for the pipeline."""

from __future__ import annotations

from typing import Any

from ranking.base_ranker import Ranker
from utils.schemas import SearchResult


class RankingService:
    """Delegates ranking to an injected ranker implementation.

    Acts as the boundary between retrieval and evaluation. Does not
    assume any specific retriever, dataset, or evaluation metric.
    """

    def __init__(self, ranker: Ranker) -> None:
        self._ranker = ranker

    @property
    def ranker(self) -> Ranker:
        """Return the underlying ranker implementation."""
        return self._ranker

    def rank(
        self,
        results: list[SearchResult],
        **kwargs: Any,
    ) -> list[SearchResult]:
        """Normalize and order retrieval outputs into a final ranked list."""
        return self._ranker.rank(results, **kwargs)
