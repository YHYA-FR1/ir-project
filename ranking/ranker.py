"""Minimal score-based ranker placeholder."""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from utils.schemas import SearchResult


@runtime_checkable
class Ranker(Protocol):
    """Contract for ranking retrieved results."""

    def rank(self, results: list[SearchResult]) -> list[SearchResult]:
        """Return results ordered by relevance score."""
        ...


class ScoreRanker:
    """Placeholder ranker that orders results by descending score."""

    def rank(self, results: list[SearchResult]) -> list[SearchResult]:
        """Sort results by score and assign rank positions."""
        ranked = sorted(results, key=lambda r: r.score, reverse=True)
        return [
            SearchResult(
                doc_id=result.doc_id,
                score=result.score,
                rank=index + 1,
                model=result.model,
            )
            for index, result in enumerate(ranked)
        ]
