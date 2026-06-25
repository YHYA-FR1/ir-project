"""Backward-compatible shim for hybrid result fusion.

Canonical fusion lives in ``retrieval.hybrid_retriever`` (``fuse_rrf``,
``fuse_weighted``), which ``HybridRetriever`` calls in parallel mode.
``FusionRanker`` delegates there for imports that predate that decision.
"""

from __future__ import annotations

import warnings
from typing import Any

import config
from ranking.base_ranker import BaseRanker
from ranking.score_ranker import ScoreRanker
from retrieval.hybrid_retriever import fuse_rrf, fuse_weighted
from utils.schemas import SearchResult

_DEPRECATION_MESSAGE = (
    "FusionRanker is deprecated. Hybrid fusion is owned by "
    "retrieval.hybrid_retriever (fuse_rrf, fuse_weighted) via HybridRetriever. "
    "Import those functions or use HybridRetriever directly."
)


class FusionRanker(BaseRanker):
    """Deprecated compatibility wrapper around hybrid fusion helpers.

    New code should use ``HybridRetriever`` or import ``fuse_rrf`` /
    ``fuse_weighted`` from ``retrieval.hybrid_retriever``.
    """

    def __init__(self, strategy: str = "weighted") -> None:
        warnings.warn(_DEPRECATION_MESSAGE, DeprecationWarning, stacklevel=2)
        self.strategy = strategy
        self._fallback = ScoreRanker()

    def rank(
        self,
        results: list[SearchResult],
        **kwargs: Any,
    ) -> list[SearchResult]:
        """Rank a single result list or delegate to hybrid fusion helpers."""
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
        """Delegate to ``retrieval.hybrid_retriever.fuse_weighted``."""
        return fuse_weighted(
            result_lists,
            weights=weights,
            model_name=kwargs.get("model_name", config.MODEL_NAMES["hybrid"]),
        )

    def fuse_rrf(
        self,
        result_lists: dict[str, list[SearchResult]],
        k: int = 60,
        **kwargs: Any,
    ) -> list[SearchResult]:
        """Delegate to ``retrieval.hybrid_retriever.fuse_rrf``."""
        return fuse_rrf(
            result_lists,
            k=k,
            model_name=kwargs.get("model_name", config.MODEL_NAMES["hybrid"]),
        )
