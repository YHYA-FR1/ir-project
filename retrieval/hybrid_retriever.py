"""Hybrid retriever combining BM25 and embedding retrieval."""

from __future__ import annotations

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
    """Fuse multiple ranked lists with reciprocal rank fusion."""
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
    """Fuse multiple ranked lists with weighted min-max normalized scores."""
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


class HybridRetriever(BaseRetriever):
    """Combine BM25 and embedding retrieval in serial or parallel modes.

    Query handling: the same raw ``query_text`` is passed unchanged to each
    sub-retriever.  Each sub-retriever applies its injected preprocessing
    profile internally (``lexical_full`` for BM25, ``embedding_light`` for
    embeddings) via ``PreprocessingManager.hybrid_bundle()``.
    """

    model_name = config.MODEL_NAMES["hybrid"]

    def __init__(
        self,
        bm25_retriever: BM25Retriever,
        embedding_retriever: EmbeddingRetriever,
        mode: str = "parallel",
        fusion_strategy: str = "rrf",
        candidate_factor: int = 3,
        fusion_ranker: Any | None = None,
    ) -> None:
        self._bm25_retriever = bm25_retriever
        self._embedding_retriever = embedding_retriever
        self._mode = mode
        self._fusion_strategy = fusion_strategy
        self._candidate_factor = max(candidate_factor, 1)
        self._fusion_ranker = fusion_ranker

    def search(
        self,
        query_text: str,
        top_k: int = 10,
        **kwargs: Any,
    ) -> list[SearchResult]:
        """Search by combining BM25 and embedding scores."""
        mode = kwargs.get("mode", self._mode)
        if mode == "parallel":
            return self._search_parallel(query_text, top_k, **kwargs)
        if mode == "serial":
            return self._search_serial(query_text, top_k, **kwargs)
        raise ValueError(
            f"Unknown hybrid mode '{mode}'. Supported modes: parallel, serial"
        )

    def _search_parallel(
        self,
        query_text: str,
        top_k: int,
        **kwargs: Any,
    ) -> list[SearchResult]:
        """Run BM25 and embedding in parallel; each retriever preprocesses independently."""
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
        raise ValueError(
            f"Unknown fusion strategy '{strategy}'. Supported strategies: rrf, weighted"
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
