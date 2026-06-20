"""Hybrid retriever combining BM25 and embedding retrieval.

See ``retrieval/HYBRID_RETRIEVAL.md`` for mode selection, fusion strategies,
and UI integration notes.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import config
from retrieval.base import BaseRetriever
from retrieval.bm25_retriever import BM25Retriever
from retrieval.embedding_retriever import EmbeddingRetriever
from utils.schemas import SearchResult


def _normalize_scores(scores: dict[str, float]) -> dict[str, float]:
    """Min-max normalize scores to the [0, 1] range."""
    if not scores:
        return {}

    values = list(scores.values())
    min_score = min(values)
    max_score = max(values)
    if max_score == min_score:
        return {doc_id: 1.0 for doc_id in scores}

    scale = max_score - min_score
    return {
        doc_id: float((score - min_score) / scale)
        for doc_id, score in scores.items()
    }


def _results_to_score_map(results: list[SearchResult]) -> dict[str, float]:
    return {result.doc_id: float(result.score) for result in results}


def fuse_rrf(
    result_lists: dict[str, list[SearchResult]],
    k: int = 60,
    model_name: str = config.MODEL_NAMES["hybrid"],
) -> list[SearchResult]:
    """Fuse multiple ranked lists with Reciprocal Rank Fusion (RRF).

    For each document appearing in any list, the fused score is::

        sum(1 / (k + rank_i))   over all lists where the document appears

    Documents are sorted by descending fused score; ties break on ``doc_id``.

    Args:
        result_lists: Mapping of model name to ranked ``SearchResult`` lists.
        k: RRF dampening constant (default 60). Higher values reduce rank gaps.
        model_name: Value for ``SearchResult.model`` on fused outputs.

    Returns:
        A single ranked list with ``model`` set to ``model_name``.
    """
    fused_scores: dict[str, float] = {}

    for results in result_lists.values():
        for result in results:
            fused_scores[result.doc_id] = fused_scores.get(result.doc_id, 0.0) + (
                1.0 / (k + result.rank)
            )

    ranked_doc_ids = sorted(
        fused_scores.keys(),
        key=lambda doc_id: (-fused_scores[doc_id], doc_id),
    )

    return [
        SearchResult(
            doc_id=doc_id,
            score=float(fused_scores[doc_id]),
            rank=index + 1,
            model=model_name,
        )
        for index, doc_id in enumerate(ranked_doc_ids)
    ]


def fuse_weighted(
    result_lists: dict[str, list[SearchResult]],
    weights: dict[str, float] | None = None,
    model_name: str = config.MODEL_NAMES["hybrid"],
) -> list[SearchResult]:
    """Fuse multiple ranked lists with weighted min-max normalized scores.

    Each model's raw scores are min-max normalized to [0, 1], then combined::

        fused(doc) = sum(weight_m * normalized_score_m(doc))

    Default weights are equal (``1 / num_models``) when ``weights`` is omitted.

    Args:
        result_lists: Mapping of model name to ranked ``SearchResult`` lists.
        weights: Optional per-model weights keyed by model name.
        model_name: Value for ``SearchResult.model`` on fused outputs.

    Returns:
        A single ranked list with ``model`` set to ``model_name``.
    """
    if not result_lists:
        return []

    model_names = list(result_lists.keys())
    default_weight = 1.0 / len(model_names)
    resolved_weights = {
        name: float(weights.get(name, default_weight)) if weights else default_weight
        for name in model_names
    }

    fused_scores: dict[str, float] = {}
    for name, results in result_lists.items():
        normalized = _normalize_scores(_results_to_score_map(results))
        weight = resolved_weights[name]
        for doc_id, score in normalized.items():
            fused_scores[doc_id] = fused_scores.get(doc_id, 0.0) + (weight * score)

    ranked_doc_ids = sorted(
        fused_scores.keys(),
        key=lambda doc_id: (-fused_scores[doc_id], doc_id),
    )

    return [
        SearchResult(
            doc_id=doc_id,
            score=float(fused_scores[doc_id]),
            rank=index + 1,
            model=model_name,
        )
        for index, doc_id in enumerate(ranked_doc_ids)
    ]


@dataclass
class HybridConfig:
    """Configuration bundle for ``HybridRetriever`` (UI-friendly).

    Pass to ``HybridRetriever.from_config`` together with injected retrievers.
    Search-time kwargs (``mode``, ``fusion_strategy``, ``weights``, ``rrf_k``)
    may still override these defaults per query.
    """

    mode: str = "parallel"
    fusion_strategy: str = "rrf"
    candidate_factor: int = 3
    weights: dict[str, float] | None = field(default=None)
    rrf_k: int = 60


class HybridRetriever(BaseRetriever):
    """Combine BM25 and embedding retrieval in serial or parallel modes.

    Explicit mode selection::

        HybridRetriever(bm25, embedding, mode="parallel")
        HybridRetriever(bm25, embedding, mode="serial")

    Default ``mode`` is ``"parallel"`` (identical to omitting the argument).

    Modes:
        parallel — Run BM25 and embeddings independently, then fuse (RRF or
            weighted). Use when you want both signals on the full corpus.
        serial — Stage 1 retrieves ``candidate_k`` docs; stage 2 reranks only
            those candidates. Use for faster reranking over a narrowed set.

    Fusion (parallel mode only):
        rrf — Reciprocal Rank Fusion (default, scale-free).
        weighted — Min-max normalized score fusion with optional per-model weights.
    """

    model_name = config.MODEL_NAMES["hybrid"]

    SUPPORTED_MODES: tuple[str, ...] = ("parallel", "serial")
    SUPPORTED_FUSION_STRATEGIES: tuple[str, ...] = ("rrf", "weighted")
    DEFAULT_MODE: str = "parallel"
    DEFAULT_FUSION_STRATEGY: str = "rrf"

    def __init__(
        self,
        bm25_retriever: BM25Retriever,
        embedding_retriever: EmbeddingRetriever,
        mode: str = DEFAULT_MODE,
        fusion_strategy: str = DEFAULT_FUSION_STRATEGY,
        candidate_factor: int = 3,
        fusion_ranker: Any | None = None,
    ) -> None:
        self._validate_mode(mode)
        self._validate_fusion_strategy(fusion_strategy)

        self._bm25_retriever = bm25_retriever
        self._embedding_retriever = embedding_retriever
        self._mode = mode
        self._fusion_strategy = fusion_strategy
        self._candidate_factor = max(candidate_factor, 1)
        self._fusion_ranker = fusion_ranker

    @classmethod
    def from_config(
        cls,
        bm25_retriever: BM25Retriever,
        embedding_retriever: EmbeddingRetriever,
        config_bundle: HybridConfig,
        fusion_ranker: Any | None = None,
    ) -> HybridRetriever:
        """Build a retriever from a ``HybridConfig`` and injected sub-retrievers."""
        return cls(
            bm25_retriever=bm25_retriever,
            embedding_retriever=embedding_retriever,
            mode=config_bundle.mode,
            fusion_strategy=config_bundle.fusion_strategy,
            candidate_factor=config_bundle.candidate_factor,
            fusion_ranker=fusion_ranker,
        )

    @property
    def mode(self) -> str:
        """Configured hybrid mode (``parallel`` or ``serial``)."""
        return self._mode

    @property
    def fusion_strategy(self) -> str:
        """Configured fusion strategy for parallel mode (``rrf`` or ``weighted``)."""
        return self._fusion_strategy

    @property
    def candidate_factor(self) -> int:
        """Multiplier for serial-mode candidate pool size (``top_k * factor``)."""
        return self._candidate_factor

    @staticmethod
    def _validate_mode(mode: str) -> None:
        if mode not in HybridRetriever.SUPPORTED_MODES:
            supported = ", ".join(HybridRetriever.SUPPORTED_MODES)
            raise ValueError(
                f"Unknown hybrid mode '{mode}'. Supported modes: {supported}"
            )

    @staticmethod
    def _validate_fusion_strategy(fusion_strategy: str) -> None:
        if fusion_strategy not in HybridRetriever.SUPPORTED_FUSION_STRATEGIES:
            supported = ", ".join(HybridRetriever.SUPPORTED_FUSION_STRATEGIES)
            raise ValueError(
                f"Unknown fusion strategy '{fusion_strategy}'. "
                f"Supported strategies: {supported}"
            )

    def search(
        self,
        query_text: str,
        top_k: int = 10,
        **kwargs: Any,
    ) -> list[SearchResult]:
        """Search by combining BM25 and embedding scores.

        Per-call ``mode`` and ``fusion_strategy`` kwargs override instance defaults.
        """
        mode = kwargs.get("mode", self._mode)
        self._validate_mode(mode)
        if mode == "parallel":
            return self._search_parallel(query_text, top_k, **kwargs)
        if mode == "serial":
            return self._search_serial(query_text, top_k, **kwargs)
        supported = ", ".join(self.SUPPORTED_MODES)
        raise ValueError(f"Unknown hybrid mode '{mode}'. Supported modes: {supported}")

    def _search_parallel(
        self,
        query_text: str,
        top_k: int,
        **kwargs: Any,
    ) -> list[SearchResult]:
        """Run BM25 and embedding in parallel, then fuse ranked lists."""
        candidate_k = max(top_k, kwargs.get("candidate_k", top_k))
        bm25_results = self._bm25_retriever.search(query_text, top_k=candidate_k)
        embedding_results = self._embedding_retriever.search(
            query_text,
            top_k=candidate_k,
        )

        result_lists = {
            self._bm25_retriever.model_name: bm25_results,
            self._embedding_retriever.model_name: embedding_results,
        }

        fused = self._fuse(result_lists, **kwargs)
        return self._finalize_hybrid_results(fused, top_k)

    def _search_serial(
        self,
        query_text: str,
        top_k: int,
        **kwargs: Any,
    ) -> list[SearchResult]:
        """Retrieve candidates with stage 1, rerank with stage 2 within that set."""
        stage1 = kwargs.get("stage1", self._bm25_retriever.model_name)
        stage2 = kwargs.get("stage2", self._embedding_retriever.model_name)
        candidate_k = max(
            top_k,
            kwargs.get("candidate_k", top_k * self._candidate_factor),
        )

        stage1_results = self._retrieve_with_model(stage1, query_text, candidate_k)
        candidate_ids = {result.doc_id for result in stage1_results}
        if not candidate_ids:
            return []

        stage2_results = self._retrieve_with_model(stage2, query_text, candidate_k)
        reranked = [
            result
            for result in stage2_results
            if result.doc_id in candidate_ids
        ]

        return self._finalize_hybrid_results(reranked, top_k)

    def _retrieve_with_model(
        self,
        model_name: str,
        query_text: str,
        top_k: int,
    ) -> list[SearchResult]:
        if model_name == self._bm25_retriever.model_name:
            return self._bm25_retriever.search(query_text, top_k=top_k)
        if model_name == self._embedding_retriever.model_name:
            return self._embedding_retriever.search(query_text, top_k=top_k)
        raise ValueError(f"Unknown stage model '{model_name}' for hybrid retrieval")

    def _fuse(
        self,
        result_lists: dict[str, list[SearchResult]],
        **kwargs: Any,
    ) -> list[SearchResult]:
        if self._fusion_ranker is not None:
            return self._fusion_ranker.fuse(result_lists, **kwargs)

        strategy = kwargs.get("fusion_strategy", self._fusion_strategy)
        self._validate_fusion_strategy(strategy)
        if strategy == "rrf":
            return fuse_rrf(
                result_lists,
                k=int(kwargs.get("rrf_k", 60)),
                model_name=self.model_name,
            )
        if strategy == "weighted":
            return fuse_weighted(
                result_lists,
                weights=kwargs.get("weights"),
                model_name=self.model_name,
            )
        supported = ", ".join(self.SUPPORTED_FUSION_STRATEGIES)
        raise ValueError(
            f"Unknown fusion strategy '{strategy}'. Supported strategies: {supported}"
        )

    def _finalize_hybrid_results(
        self,
        results: list[SearchResult],
        top_k: int,
    ) -> list[SearchResult]:
        """Trim, re-rank, and normalize hybrid output to the frozen contract."""
        if not results or top_k <= 0:
            return []

        ranked_doc_ids = sorted(
            {result.doc_id for result in results},
            key=lambda doc_id: (
                -max(result.score for result in results if result.doc_id == doc_id),
                doc_id,
            ),
        )[:top_k]

        return [
            SearchResult(
                doc_id=doc_id,
                score=float(
                    max(result.score for result in results if result.doc_id == doc_id)
                ),
                rank=index + 1,
                model=self.model_name,
            )
            for index, doc_id in enumerate(ranked_doc_ids)
        ]
