"""Default score-based ranker."""

from __future__ import annotations

from typing import Any

from ranking.base_ranker import BaseRanker
from utils.schemas import SearchResult


class ScoreRanker(BaseRanker):
    """Sort results by descending score and assign stable ranks.

    Tied scores are broken deterministically by doc_id so ordering
    is reproducible across runs.
    """

    def rank(
        self,
        results: list[SearchResult],
        **kwargs: Any,
    ) -> list[SearchResult]:
        """Return a new ranked list without mutating the input."""
        if not results:
            return []

        sorted_results = sorted(
            results,
            key=lambda result: (-result.score, result.doc_id),
        )
        return [
            SearchResult(
                doc_id=result.doc_id,
                score=result.score,
                rank=index + 1,
                model=result.model,
            )
            for index, result in enumerate(sorted_results)
        ]
