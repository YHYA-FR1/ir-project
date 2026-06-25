"""Pipeline-owned PRF benchmarks and retrieval diagnostics."""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import Any

from evaluation.evaluation_service import EvaluationService
from pipeline.prf_orchestration import (
    PRF_SECOND_PASS_EXECUTOR,
    enrich_prf_context,
    orchestrate_prf_search,
)
from query_refinement.prf_adapter import PRF_EMBEDDING_DISABLED_MESSAGE, PRF_LEXICAL_MODELS
from query_refinement.prf_context import PRFContext
from query_refinement.prf_diagnostics import (
    diagnose_prf_model_support,
    diagnose_prf_distribution_from_metadata,
)
from query_refinement.query_refiner import RefinementConfig, create_query_refiner
from utils.schemas import Qrels, Query, RunResults, SearchResult


@dataclass
class PRFComparisonResult:
    """Baseline vs PRF metrics on a controlled sample."""

    query_id: str
    model_name: str
    baseline_query: str
    prf_query: str
    prf_applied: bool
    prf_status: str
    should_rerun_search: bool
    second_pass_executed: bool
    baseline_metrics: dict[str, float]
    prf_metrics: dict[str, float]
    delta: dict[str, float]
    notes: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)


def _to_run_results(query_id: str, results: list[SearchResult]) -> RunResults:
    return {query_id: results}


def compare_prf_against_baseline(
    query: Query,
    *,
    prf_context: PRFContext,
    qrels: Qrels,
    k: int = 10,
    refinement_config: RefinementConfig | None = None,
) -> PRFComparisonResult:
    """Run baseline and PRF-expanded retrieval; pipeline owns all search execution."""
    if prf_context.retriever is None:
        raise ValueError("compare_prf_against_baseline requires prf_context.retriever (pipeline)")

    config = refinement_config or RefinementConfig(
        enable_spell_correction=False,
        enable_synonym_expansion=False,
        enable_wordnet_expansion=False,
        enable_prf=True,
        enable_rewriting=False,
        prf_top_k=k,
        prf_min_term_frequency=1,
    )
    evaluator = EvaluationService()
    retriever = prf_context.retriever
    enriched = enrich_prf_context(prf_context, retriever)

    support = diagnose_prf_model_support(enriched, enabled_models=config.prf_enabled_models)
    if not support.supported:
        if support.user_message:
            warnings.warn(support.user_message, UserWarning, stacklevel=2)
        empty_metrics = evaluator.evaluate({}, qrels, k=k)
        return PRFComparisonResult(
            query_id=query.query_id,
            model_name=enriched.model_name,
            baseline_query=query.text,
            prf_query=query.text,
            prf_applied=False,
            prf_status=support.reason,
            should_rerun_search=False,
            second_pass_executed=False,
            baseline_metrics=empty_metrics,
            prf_metrics=empty_metrics,
            delta={key: 0.0 for key in empty_metrics},
            notes=[support.user_message or f"PRF not supported: {support.reason}"],
            metadata={
                "prf_model_supported": False,
                "prf_explicitly_disabled": True,
                "prf_fallback": False,
            },
        )

    baseline_results = retriever.search(
        query.text,
        top_k=k,
        **enriched.search_kwargs,
    )
    baseline_metrics = evaluator.evaluate(
        _to_run_results(query.query_id, baseline_results),
        qrels,
        k=k,
    )

    refiner = create_query_refiner(config)
    orchestrated = orchestrate_prf_search(
        query,
        query_refiner=refiner,
        retriever=retriever,
        prf_context=enriched,
        top_k=k,
    )

    prf_status = str(orchestrated.metadata.get("prf_status", "unknown"))
    prf_applied = prf_status == "applied"
    should_rerun = orchestrated.requires_second_search

    prf_metrics = evaluator.evaluate(
        _to_run_results(query.query_id, orchestrated.final_results),
        qrels,
        k=k,
    )

    delta = {
        key: prf_metrics.get(key, 0.0) - baseline_metrics.get(key, 0.0)
        for key in baseline_metrics
    }

    return PRFComparisonResult(
        query_id=query.query_id,
        model_name=enriched.model_name,
        baseline_query=query.text,
        prf_query=orchestrated.refined.query.text,
        prf_applied=prf_applied,
        prf_status=prf_status,
        should_rerun_search=should_rerun,
        second_pass_executed=orchestrated.second_pass_executed,
        baseline_metrics=baseline_metrics,
        prf_metrics=prf_metrics,
        delta=delta,
        notes=list(orchestrated.refined.notes),
        metadata={
            **orchestrated.metadata,
            "prf_second_pass_executor": PRF_SECOND_PASS_EXECUTOR,
            "prf_distribution_diagnostic": diagnose_prf_distribution_from_metadata(
                orchestrated.metadata,
                notes=list(orchestrated.refined.notes),
            ).to_dict(),
        },
    )


def summarize_prf_comparison(results: list[PRFComparisonResult]) -> dict[str, Any]:
    """Aggregate PRF comparison deltas across a sample."""
    if not results:
        return {"count": 0, "improved": 0, "degraded": 0, "unchanged": 0}

    improved = 0
    degraded = 0
    unchanged = 0
    applied = 0
    for item in results:
        if item.prf_applied:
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
        "prf_applied_count": applied,
        "improved": improved,
        "degraded": degraded,
        "unchanged": unchanged,
        "avg_precision_delta": sum(r.delta.get("precision_at_k", 0.0) for r in results) / len(results),
        "avg_ndcg_delta": sum(r.delta.get("ndcg_at_k", 0.0) for r in results) / len(results),
        "avg_map_delta": sum(r.delta.get("map_at_k", 0.0) for r in results) / len(results),
        "recommend_enable": improved > degraded and applied > 0,
    }


def run_prf_model_matrix(
    query: Query,
    *,
    contexts: dict[str, PRFContext],
    qrels: Qrels,
    k: int = 10,
) -> dict[str, Any]:
    """Compare baseline vs PRF per model; pipeline executes all retrieval."""
    comparisons: list[PRFComparisonResult] = []
    support_reports: dict[str, dict[str, Any]] = {}

    for model_name, context in sorted(contexts.items()):
        support = diagnose_prf_model_support(context)
        support_reports[model_name] = {
            "supported": support.supported,
            "reason": support.reason,
            "profile": support.preprocessing_profile,
            "lexical_native": model_name in PRF_LEXICAL_MODELS,
            "explicitly_disabled": support.explicitly_disabled,
            "user_message": support.user_message,
            "embedding_blocked": (
                model_name == "embedding" and not support.supported
            ),
        }
        comparisons.append(
            compare_prf_against_baseline(
                query,
                prf_context=context,
                qrels=qrels,
                k=k,
            )
        )

    summary = summarize_prf_comparison(comparisons)
    return {
        "support": support_reports,
        "comparisons": [
            {
                "model": item.model_name,
                "prf_applied": item.prf_applied,
                "prf_status": item.prf_status,
                "should_rerun_search": item.should_rerun_search,
                "second_pass_executed": item.second_pass_executed,
                "second_pass_executor": PRF_SECOND_PASS_EXECUTOR,
                "delta": item.delta,
            }
            for item in comparisons
        ],
        "summary": summary,
    }
