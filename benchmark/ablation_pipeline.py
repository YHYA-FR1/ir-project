"""Isolated per-query execution for ablation conditions (benchmark-only)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

from benchmark.ablation_adapters import merge_runtime_context, prf_context_with_feedback
from benchmark.ablation_config import AblationCondition
from pipeline.prf_orchestration import (
    execute_prf_second_pass,
    enrich_prf_context_query_scope,
    search_results_to_feedback_documents,
)
from query_refinement.base import ExpandedQuery
from query_refinement.prf_expander import PRFExpansionResult
from query_refinement.query_refiner import QueryRefinerService
from utils.schemas import Query, SearchResult


SearchFn = Callable[[str, int], list[SearchResult]]


@dataclass
class AblationQueryOutcome:
    """Result of one query under one ablation condition."""

    ranked_results: list[SearchResult]
    refined: ExpandedQuery | None = None
    requires_second_search: bool = False
    second_pass_executed: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)


def execute_ablation_query(
    query: Query,
    *,
    condition: AblationCondition,
    refiner: QueryRefinerService,
    search: SearchFn,
    top_k: int,
    runtime_context: Any | None = None,
    prf_context: Any | None = None,
) -> AblationQueryOutcome:
    """Run one query through refinement + retrieval for an ablation arm.

    Isolated per call: no shared mutable refinement state between conditions.
    PRF second-pass retrieval follows the same pipeline contract as runtime.
    """
    config = refiner.config

    if condition.enable_prf and config.prf_expansion_enabled():
        return _execute_with_prf(
            query,
            condition=condition,
            refiner=refiner,
            search=search,
            top_k=top_k,
            runtime_context=runtime_context,
            prf_context=prf_context,
        )

    refined = refiner.refine(query, context=runtime_context)
    results = search(refined.query.text, top_k)
    return AblationQueryOutcome(
        ranked_results=results,
        refined=refined,
        metadata={
            "ablation_condition": condition.name,
            "enabled_phases": list(condition.enabled_phases()),
        },
    )


def _execute_with_prf(
    query: Query,
    *,
    condition: AblationCondition,
    refiner: QueryRefinerService,
    search: SearchFn,
    top_k: int,
    runtime_context: Any | None,
    prf_context: Any | None,
) -> AblationQueryOutcome:
    """PRF path: pre-refine (no feedback) → first pass → PRF → optional second pass."""
    if prf_context is None:
        raise ValueError("PRF ablation condition requires prf_context")

    config = refiner.config
    pre_ctx = _context_without_prf_feedback(runtime_context)
    pre_refined = refiner.refine(query, context=pre_ctx)

    feedback_k = config.prf_top_k
    first_pass = search(pre_refined.query.text, feedback_k)
    feedback_documents = search_results_to_feedback_documents(
        first_pass,
        prf_context.documents if prf_context.documents else None,
        text_profile=prf_context.text_profile,
        resolve_doc_text=prf_context.resolve_doc_text,
    )

    enriched = enrich_prf_context_query_scope(prf_context, feedback_documents)
    prf_with_feedback = prf_context_with_feedback(enriched, feedback_documents)
    final_ctx = _merge_prf_into_context(runtime_context, prf_with_feedback)
    final_refined = refiner.refine(pre_refined.query, context=final_ctx)

    requires_second = bool(final_refined.metadata.get("should_rerun_search", False))
    expansion = PRFExpansionResult(
        expanded_text=final_refined.query.text,
        selected_terms=list(final_refined.metadata.get("prf_selected_terms", [])),
        notes=list(final_refined.notes),
        metadata=dict(final_refined.metadata),
        applied=final_refined.metadata.get("prf_status") == "applied",
        should_rerun_search=requires_second,
        prf_rerun_reason=final_refined.metadata.get("prf_rerun_reason"),
        original_text=query.text,
    )

    if requires_second:
        final_results, second_executed = execute_prf_second_pass(
            prf_context.retriever,
            expansion,
            top_k=top_k,
        )
        if not second_executed:
            final_results = search(pre_refined.query.text, top_k)
    else:
        final_results = search(pre_refined.query.text, top_k)
        second_executed = False

    return AblationQueryOutcome(
        ranked_results=final_results,
        refined=final_refined,
        requires_second_search=requires_second,
        second_pass_executed=second_executed,
        metadata={
            "ablation_condition": condition.name,
            "prf_pipeline_active": True,
            "requires_second_search": requires_second,
            "prf_second_pass_executed": second_executed,
            "enabled_phases": list(condition.enabled_phases()),
        },
    )


def _context_without_prf_feedback(runtime_context: Any | None) -> Any | None:
    """Pre-PRF refine: embedding context only (no feedback-driven PRF)."""
    if runtime_context is None:
        return None
    from query_refinement.runtime_context import RefinementRuntimeContext

    if isinstance(runtime_context, RefinementRuntimeContext):
        return RefinementRuntimeContext(
            embedding=runtime_context.embedding,
            prf=None,
        )
    return runtime_context


def _merge_prf_into_context(
    runtime_context: Any | None,
    prf_context: Any,
) -> Any:
    from query_refinement.runtime_context import RefinementRuntimeContext

    if isinstance(runtime_context, RefinementRuntimeContext):
        return RefinementRuntimeContext(
            embedding=runtime_context.embedding,
            prf=prf_context,
        )
    return merge_runtime_context(embedding=None, prf=prf_context)
