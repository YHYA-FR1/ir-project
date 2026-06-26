"""End-to-end search pipeline orchestration."""

from pipeline.prf_diagnostics import (
    PRFComparisonResult,
    compare_prf_against_baseline,
    run_prf_model_matrix,
    summarize_prf_comparison,
)
from pipeline.prf_orchestration import (
    PRF_SECOND_PASS_EXECUTOR,
    PRFOrchestrationResult,
    build_idf_weights_from_retriever,
    enrich_prf_context,
    enrich_prf_context_query_scope,
    execute_prf_second_pass,
    orchestrate_prf_search,
    search_results_to_feedback_documents,
)
from pipeline.search_pipeline import Pipeline, PipelineResult, SearchPipeline, create_default_pipeline

__all__ = [
    "PRFComparisonResult",
    "PRF_SECOND_PASS_EXECUTOR",
    "PRFOrchestrationResult",
    "Pipeline",
    "PipelineResult",
    "SearchPipeline",
    "compare_prf_against_baseline",
    "create_default_pipeline",
    "execute_prf_second_pass",
    "orchestrate_prf_search",
    "run_prf_model_matrix",
    "summarize_prf_comparison",
    "search_results_to_feedback_documents",
]
