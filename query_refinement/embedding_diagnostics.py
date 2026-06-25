"""Diagnostics for Phase 4 embedding semantic expansion."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

from evaluation.evaluation_service import EvaluationService
from query_refinement.embedding_context import EmbeddingExpansionContext
from query_refinement.query_refiner import RefinementConfig, create_query_refiner
from query_refinement.runtime_context import RefinementRuntimeContext
from utils.schemas import Qrels, Query, RunResults, SearchResult

SearchFn = Callable[[str, int], list[SearchResult]]


@dataclass
class EmbeddingComparisonResult:
    """Baseline vs embedding-expanded metrics on a controlled sample."""

    query_id: str
    baseline_query: str
    expanded_query: str
    embedding_applied: bool
    embedding_status: str
    baseline_metrics: dict[str, float]
    expanded_metrics: dict[str, float]
    delta: dict[str, float]
    notes: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)


def _to_run_results(query_id: str, results: list[SearchResult]) -> RunResults:
    return {query_id: results}


def compare_embedding_expansion_against_baseline(
    query: Query,
    *,
    search: SearchFn,
    embedding_context: EmbeddingExpansionContext,
    qrels: Qrels,
    refinement_config: RefinementConfig | None = None,
    k: int = 10,
) -> EmbeddingComparisonResult:
    """Compare baseline vs embedding-expanded retrieval on a small controlled subset."""
    config = refinement_config or RefinementConfig(
        enable_spell_correction=False,
        enable_synonym_expansion=False,
        enable_wordnet_expansion=False,
        enable_embedding_expansion=True,
        enable_prf=False,
        enable_rewriting=False,
        embedding_neighbor_pool=20,
        embedding_expansion_size=3,
    )
    evaluator = EvaluationService()
    refiner = create_query_refiner(config)
    runtime = RefinementRuntimeContext(embedding=embedding_context)

    baseline_results = search(query.text, k)
    baseline_metrics = evaluator.evaluate(
        _to_run_results(query.query_id, baseline_results),
        qrels,
        k=k,
    )

    refined = refiner.refine(query, context=runtime)
    expanded_results = search(refined.query.text, k)
    expanded_metrics = evaluator.evaluate(
        _to_run_results(query.query_id, expanded_results),
        qrels,
        k=k,
    )

    status = str(refined.metadata.get("embedding_status", "unknown"))
    applied = status == "applied"
    delta = {
        key: expanded_metrics.get(key, 0.0) - baseline_metrics.get(key, 0.0)
        for key in baseline_metrics
    }

    return EmbeddingComparisonResult(
        query_id=query.query_id,
        baseline_query=query.text,
        expanded_query=refined.query.text,
        embedding_applied=applied,
        embedding_status=status,
        baseline_metrics=baseline_metrics,
        expanded_metrics=expanded_metrics,
        delta=delta,
        notes=list(refined.notes),
        metadata=dict(refined.metadata),
    )


def summarize_embedding_comparison(results: list[EmbeddingComparisonResult]) -> dict[str, Any]:
    """Aggregate embedding expansion deltas across a sample."""
    if not results:
        return {"count": 0, "improved": 0, "degraded": 0, "unchanged": 0}

    improved = degraded = unchanged = applied = 0
    for item in results:
        if item.embedding_applied:
            applied += 1
        ndcg_delta = item.delta.get("ndcg_at_k", 0.0)
        if ndcg_delta > 0:
            improved += 1
        elif ndcg_delta < 0:
            degraded += 1
        else:
            unchanged += 1

    return {
        "count": len(results),
        "embedding_applied_count": applied,
        "improved": improved,
        "degraded": degraded,
        "unchanged": unchanged,
        "avg_precision_delta": sum(r.delta.get("precision_at_k", 0.0) for r in results) / len(results),
        "avg_ndcg_delta": sum(r.delta.get("ndcg_at_k", 0.0) for r in results) / len(results),
        "avg_map_delta": sum(r.delta.get("map_at_k", 0.0) for r in results) / len(results),
        "recommend_enable": improved > degraded and applied > 0,
    }
