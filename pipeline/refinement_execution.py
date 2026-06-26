"""Unified enhanced-query execution (refinement + retrieval + optional PRF).

Reuses the ablation pipeline contract: pre-refine with embedding context,
first retrieval for PRF feedback, PRF expansion, optional second pass.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

from pipeline.prf_orchestration import (
    execute_prf_second_pass,
    enrich_prf_context,
    search_results_to_feedback_documents,
)
from query_refinement.base import ExpandedQuery
from query_refinement.prf_expander import PRFExpansionResult
from query_refinement.query_refiner import QueryRefinerService
from query_refinement.refinement_logging import (
    build_refinement_trace,
    enrich_trace_expansion_stages,
)
from query_refinement.runtime_context import RefinementRuntimeContext
from runtime.refinement_context import resolve_prf_retriever
from utils.schemas import Query, SearchResult

SearchFn = Callable[[str, int], list[SearchResult]]


@dataclass
class EnhancedQueryOutcome:
    """Result of one query through the enhanced refinement pipeline."""

    ranked_results: list[SearchResult]
    refined: ExpandedQuery | None = None
    pre_refined: ExpandedQuery | None = None
    requires_second_search: bool = False
    second_pass_executed: bool = False
    refinement_trace: dict[str, Any] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)


def context_without_prf_feedback(runtime_context: Any | None) -> Any | None:
    """Pre-PRF refine: embedding context only (no feedback-driven PRF)."""
    if runtime_context is None:
        return None
    if isinstance(runtime_context, RefinementRuntimeContext):
        return RefinementRuntimeContext(
            embedding=runtime_context.embedding,
            prf=None,
        )
    return runtime_context


def merge_prf_into_context(runtime_context: Any | None, prf_context: Any) -> Any:
    if isinstance(runtime_context, RefinementRuntimeContext):
        return RefinementRuntimeContext(
            embedding=runtime_context.embedding,
            prf=prf_context,
        )
    from benchmark.ablation_adapters import merge_runtime_context

    return merge_runtime_context(embedding=None, prf=prf_context)


def execute_enhanced_query(
    query: Query,
    *,
    refiner: QueryRefinerService,
    search: SearchFn,
    top_k: int,
    runtime_context: Any | None = None,
    prf_context: Any | None = None,
    prf_pipeline_active: bool = False,
) -> EnhancedQueryOutcome:
    """Run one query through rule-based → WordNet → embedding → retrieval → PRF → retrieval."""
    config = refiner.config

    if prf_pipeline_active and config.prf_expansion_enabled():
        if prf_context is None:
            raise ValueError("PRF pipeline active but prf_context is missing")
        return _execute_with_prf(
            query,
            refiner=refiner,
            search=search,
            top_k=top_k,
            runtime_context=runtime_context,
            prf_context=prf_context,
        )

    refined = refiner.refine(query, context=runtime_context)
    results = search(refined.query.text, top_k)
    trace = enrich_trace_expansion_stages(
        build_refinement_trace(query.text, pre_refined=refined),
        config,
    )
    return EnhancedQueryOutcome(
        ranked_results=results,
        refined=refined,
        pre_refined=refined,
        refinement_trace=trace,
        metadata={"prf_pipeline_active": False},
    )


def _execute_with_prf(
    query: Query,
    *,
    refiner: QueryRefinerService,
    search: SearchFn,
    top_k: int,
    runtime_context: Any | None,
    prf_context: Any,
) -> EnhancedQueryOutcome:
    config = refiner.config
    pre_ctx = context_without_prf_feedback(runtime_context)
    pre_refined = refiner.refine(query, context=pre_ctx)

    feedback_k = config.prf_top_k
    first_pass = search(pre_refined.query.text, feedback_k)
    feedback_documents = search_results_to_feedback_documents(
        first_pass,
        prf_context.documents,
        text_profile=prf_context.text_profile,
    )

    lexical_retriever = resolve_prf_retriever(prf_context.retriever)
    enriched = enrich_prf_context(prf_context, lexical_retriever)
    from dataclasses import replace

    prf_with_feedback = replace(enriched, feedback_documents=feedback_documents)
    final_ctx = merge_prf_into_context(runtime_context, prf_with_feedback)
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
            search_kwargs=prf_context.search_kwargs,
        )
        if not second_executed:
            final_results = search(pre_refined.query.text, top_k)
    else:
        final_results = search(pre_refined.query.text, top_k)
        second_executed = False

    trace = enrich_trace_expansion_stages(
        build_refinement_trace(
            query.text,
            pre_refined=pre_refined,
            final_refined=final_refined,
        ),
        config,
    )

    return EnhancedQueryOutcome(
        ranked_results=final_results,
        refined=final_refined,
        pre_refined=pre_refined,
        requires_second_search=requires_second,
        second_pass_executed=second_executed,
        refinement_trace=trace,
        metadata={
            "prf_pipeline_active": True,
            "requires_second_search": requires_second,
            "prf_second_pass_executed": second_executed,
            "first_pass_count": len(first_pass),
        },
    )
