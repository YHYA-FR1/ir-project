"""Pipeline-owned PRF retrieval orchestration.

PRF (query_refinement) is transformer-only: it analyzes feedback and proposes
expansion. This module is the sole owner of first- and second-pass retrieval
execution when PRF is enabled.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from typing import Any, Callable

from query_refinement.base import ExpandedQuery
from query_refinement.prf_context import PRFContext
from query_refinement.prf_expander import PRFExpansionResult
from query_refinement.prf_feedback import (
    FeedbackDocument,
    validate_feedback_documents_neutral,
)
from query_refinement.query_refiner import QueryRefinerService
from utils.schemas import Document, Query, SearchResult

PRF_SECOND_PASS_EXECUTOR = "pipeline_orchestrator"


def search_results_to_feedback_documents(
    results: list[SearchResult],
    documents: dict[str, Document],
    *,
    text_profile: Any | None = None,
) -> list[FeedbackDocument]:
    """Convert retriever ``SearchResult`` output to retriever-neutral PRF feedback.

    This is the ONLY place retriever-specific result shapes enter the PRF path.
    """
    feedback: list[FeedbackDocument] = []
    for result in results:
        corpus_doc = documents.get(result.doc_id)
        content = corpus_doc.text if corpus_doc is not None else ""
        tokens = None
        if text_profile is not None and content:
            tokens = text_profile.process_document(content)
        feedback.append(
            FeedbackDocument(
                doc_id=result.doc_id,
                content=content,
                tokens=tokens,
                score=float(result.score),
                rank=int(result.rank),
                metadata={},
            )
        )
    validate_feedback_documents_neutral(feedback)
    return feedback


def build_idf_weights_from_retriever(retriever: Any) -> dict[str, float] | None:
    """Build IDF weights from a fitted lexical retriever index (pipeline-only)."""
    index = getattr(retriever, "index", None)
    inverted_index = getattr(index, "inverted_index", None)
    doc_ids = getattr(index, "doc_ids", None)
    if not inverted_index or not doc_ids:
        return None

    n_docs = len(doc_ids)
    return {
        term: math.log((n_docs + 1) / (len(postings) + 1)) + 1.0
        for term, postings in inverted_index.items()
    }


def enrich_prf_context(prf_context: PRFContext, retriever: Any) -> PRFContext:
    """Attach pipeline-derived IDF weights when not already on context."""
    if prf_context.idf_weights is not None:
        return prf_context
    weights = build_idf_weights_from_retriever(retriever)
    if weights is None:
        return prf_context
    return replace(prf_context, idf_weights=weights)


@dataclass
class PRFOrchestrationResult:
    """Outcome of a pipeline PRF search flow."""

    final_results: list[SearchResult]
    refined: ExpandedQuery
    first_pass_results: list[SearchResult]
    requires_second_search: bool
    second_pass_executed: bool
    metadata: dict[str, Any] = field(default_factory=dict)


def execute_prf_second_pass(
    retriever: Any,
    expansion: PRFExpansionResult,
    *,
    top_k: int | None = None,
    search_kwargs: dict[str, Any] | None = None,
) -> tuple[list[SearchResult], bool]:
    """Execute the second retrieval pass when PRF signals rerun.

    Pipeline/orchestrator only — PRF must never call this internally.
    """
    if not expansion.should_rerun_search:
        return [], False

    kwargs = search_kwargs or {}
    k = top_k if top_k is not None else expansion.metadata.get("prf_top_k", 10)
    results = retriever.search(
        expansion.expanded_text,
        top_k=int(k),
        **kwargs,
    )
    return results, True


def orchestrate_prf_search(
    query: Query,
    *,
    query_refiner: QueryRefinerService,
    retriever: Any,
    prf_context: PRFContext,
    top_k: int,
    search: Callable[[str, int], list[SearchResult]] | None = None,
) -> PRFOrchestrationResult:
    """Run the canonical PRF pipeline: pre-refine → first pass → PRF → optional second pass."""
    config = query_refiner.config
    search_fn = search or (lambda text, k: retriever.search(text, top_k=k, **prf_context.search_kwargs))

    if not config.prf_expansion_enabled():
        refined = query_refiner.refine(query)
        results = search_fn(refined.query.text, top_k)
        return PRFOrchestrationResult(
            final_results=results,
            refined=refined,
            first_pass_results=[],
            requires_second_search=False,
            second_pass_executed=False,
            metadata={"prf_pipeline_active": False},
        )

    pre_refined = query_refiner.refine(query, context=None)
    feedback_k = config.prf_top_k
    first_pass = search_fn(pre_refined.query.text, feedback_k)
    feedback_documents = search_results_to_feedback_documents(
        first_pass,
        prf_context.documents,
        text_profile=prf_context.text_profile,
    )

    context_with_feedback = replace(
        enrich_prf_context(prf_context, retriever),
        feedback_documents=feedback_documents,
    )
    final_refined = query_refiner.refine(pre_refined.query, context=context_with_feedback)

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
            retriever,
            expansion,
            top_k=top_k,
            search_kwargs=prf_context.search_kwargs,
        )
    else:
        final_results = search_fn(pre_refined.query.text, top_k)
        second_executed = False

    metadata = {
        **final_refined.metadata,
        "prf_pipeline_active": True,
        "prf_first_pass_executed_by": PRF_SECOND_PASS_EXECUTOR,
        "prf_second_pass_executed_by": (
            PRF_SECOND_PASS_EXECUTOR if second_executed else None
        ),
        "prf_second_pass_executed": second_executed,
        "requires_second_search": requires_second,
    }

    return PRFOrchestrationResult(
        final_results=final_results,
        refined=final_refined,
        first_pass_results=first_pass,
        requires_second_search=requires_second,
        second_pass_executed=second_executed,
        metadata=metadata,
    )
