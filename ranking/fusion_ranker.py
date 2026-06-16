"""Fusion ranker skeleton for multi-retriever score combination."""

from __future__ import annotations

from typing import Any

from ranking.base_ranker import BaseRanker
from ranking.score_ranker import ScoreRanker
from utils.schemas import SearchResult


class FusionRanker(BaseRanker):
    """Skeleton ranker for future weighted fusion and RRF strategies.

    Designed to eventually combine outputs from multiple retrievers
    (e.g. BM25 + embeddings) without embedding model-specific logic here.
    """

    def __init__(self, strategy: str = "weighted") -> None:
        self.strategy = strategy
        self._fallback = ScoreRanker()

    def rank(
        self,
        results: list[SearchResult],
        **kwargs: Any,
    ) -> list[SearchResult]:
        """Rank a single result list or delegate to a fusion strategy."""
        result_lists = kwargs.get("result_lists")
        if result_lists is not None:
            return self.fuse(result_lists, **kwargs)
        return self._fallback.rank(results, **kwargs)

    def fuse(
        self,
        result_lists: dict[str, list[SearchResult]],
        **kwargs: Any,
    ) -> list[SearchResult]:
        """Fuse multiple retriever outputs using the configured strategy."""
        if self.strategy == "weighted":
            return self.fuse_weighted(result_lists, **kwargs)
        if self.strategy == "rrf":
            return self.fuse_rrf(result_lists, **kwargs)
        raise ValueError(
            f"Unknown fusion strategy '{self.strategy}'. "
            "Supported strategies: weighted, rrf"
        )

    def fuse_weighted(
        self,
        result_lists: dict[str, list[SearchResult]],
        weights: dict[str, float] | None = None,
        **kwargs: Any,
    ) -> list[SearchResult]:
        """Combine scores with per-model weights. Implementation pending."""
        raise NotImplementedError("Weighted score fusion is not implemented yet.")

    def fuse_rrf(
        self,
        result_lists: dict[str, list[SearchResult]],
        k: int = 60,
        **kwargs: Any,
    ) -> list[SearchResult]:
        """Combine rankings with reciprocal rank fusion. Implementation pending."""
        raise NotImplementedError("Reciprocal rank fusion is not implemented yet.")
