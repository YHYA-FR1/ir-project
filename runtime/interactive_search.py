"""Interactive (UI) session wiring on top of the canonical runtime factory.

The web UI builds indexes and runs single-query searches through this module
so retriever construction and search execution match ``EngineRuntime``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

import config
from preprocessing.preprocessing_manager import (
    PreprocessingManager,
    create_preprocessing_manager,
)
from query_refinement.query_refiner import QueryRefinerService, create_query_refiner
from query_refinement.refinement_config import RefinementConfig
from query_refinement.refinement_logging import (
    build_refinement_trace,
    enrich_trace_expansion_stages,
)
from ranking.ranking_service import RankingService
from ranking.score_ranker import ScoreRanker
from runtime.document_resolution import (
    DocumentResolutionLayer,
    create_document_resolution_layer,
)
from runtime.engine_runtime import build_retriever
from runtime.prf_mode import (
    apply_prf_support_to_config,
    format_prf_skip_note,
    resolve_prf_runtime_state,
)
from runtime.refinement_context import build_refinement_runtime_context
from runtime.result_enrichment import enrich_search_results
from runtime.runtime_mode import RuntimeConfig
from search_engine.search_service import SearchEngine
from utils.schemas import Document, Query, SearchResult


SearchMode = Literal["basic", "enhanced"]


@dataclass
class RefinementOptions:
    """Search-time refinement toggles collected by the UI."""

    spell_correction: bool = True
    enable_wordnet: bool = True
    enable_embedding: bool = True
    enable_prf: bool = True


@dataclass
class IndexedSession:
    """In-memory index state shared between UI index build and search."""

    runtime_cfg: RuntimeConfig
    engine: SearchEngine
    retriever: Any
    preprocessing: PreprocessingManager
    documents: list[Document]
    doc_map: dict[str, Document]
    document_resolver: DocumentResolutionLayer
    preprocessing_profile: str
    ranker: RankingService
    chunk_vector_store: Any | None = None


def runtime_config_from_index_settings(
    *,
    dataset: str,
    model: str,
    doc_limit: int,
    bm25_k1: float,
    bm25_b: float,
    hybrid_mode: str,
    fusion_strategy: str,
    hybrid_candidate_factor: int,
    rrf_k: int,
) -> RuntimeConfig:
    """Map UI index settings to the shared ``RuntimeConfig`` object."""
    return RuntimeConfig(
        mode="integrated",
        model=model,
        doc_limit=doc_limit,
        dataset_name=dataset,
        verbose=False,
        hybrid_mode=hybrid_mode,
        hybrid_fusion=fusion_strategy,
        hybrid_candidate_factor=hybrid_candidate_factor,
        hybrid_rrf_k=rrf_k,
        bm25_k1=bm25_k1,
        bm25_b=bm25_b,
    )


def _build_all_retrievers(
    runtime_cfg: RuntimeConfig,
    documents: list[Document],
    preprocessing: PreprocessingManager,
) -> dict[str, Any]:
    """Build and register every retrieval model on the same corpus."""
    retrievers: dict[str, Any] = {}
    for model_name in config.MODEL_NAMES.values():
        retrievers[model_name] = build_retriever(
            model_name,
            documents,
            preprocessing,
            dataset_name=runtime_cfg.dataset_name,
            use_index_cache=runtime_cfg.use_index_cache,
            invalidate_index_cache=runtime_cfg.invalidate_index_cache,
            hybrid_mode=runtime_cfg.hybrid_mode,
            hybrid_fusion=runtime_cfg.hybrid_fusion,
            hybrid_candidate_factor=runtime_cfg.hybrid_candidate_factor,
            hybrid_rrf_k=runtime_cfg.hybrid_rrf_k,
            bm25_k1=runtime_cfg.bm25_k1,
            bm25_b=runtime_cfg.bm25_b,
        )
    return retrievers


def build_indexed_session(
    runtime_cfg: RuntimeConfig,
    documents: list[Document],
    *,
    preprocessing_mode: str = "integrated",
) -> IndexedSession:
    """Build retrievers for all models and wire them into ``SearchEngine``."""
    preprocessing = create_preprocessing_manager(preprocessing_mode)
    retrievers = _build_all_retrievers(runtime_cfg, documents, preprocessing)
    primary_model = runtime_cfg.model
    if primary_model not in retrievers:
        raise ValueError(
            f"Primary model {primary_model!r} is not registered. "
            f"Valid models: {sorted(retrievers)}"
        )
    retriever = retrievers[primary_model]
    engine = SearchEngine(retrievers=retrievers)
    profile = preprocessing.profile_label_for_model(primary_model)
    document_resolver = create_document_resolution_layer(
        dataset_name=runtime_cfg.dataset_name,
        documents=documents,
    )
    return IndexedSession(
        runtime_cfg=runtime_cfg,
        engine=engine,
        retriever=retriever,
        preprocessing=preprocessing,
        documents=documents,
        doc_map=document_resolver.in_memory_map(),
        document_resolver=document_resolver,
        preprocessing_profile=profile,
        ranker=RankingService(ranker=ScoreRanker()),
    )


def refinement_config_for_search(
    search_mode: SearchMode,
    options: RefinementOptions,
) -> RefinementConfig:
    """Translate UI search mode + toggles into ``RefinementConfig``."""
    qr = config.QUERY_REFINEMENT
    if search_mode != "enhanced":
        return RefinementConfig(
            enable_spell_correction=options.spell_correction,
            enable_synonym_expansion=False,
            synonym_source="static",
            enable_rewriting=False,
            enable_prf=False,
            enable_wordnet_expansion=False,
            enable_embedding_expansion=False,
            max_expansions=qr.get("max_expansions", 2),
            max_expansions_per_token=qr.get("max_expansions_per_token", 1),
            lowercase=qr.get("lowercase", True),
        )

    return RefinementConfig(
        enable_spell_correction=options.spell_correction,
        enable_synonym_expansion=False,
        synonym_source="wordnet",
        enable_rewriting=False,
        enable_wordnet_expansion=options.enable_wordnet,
        enable_embedding_expansion=options.enable_embedding,
        enable_prf=options.enable_prf,
        max_expansions=qr.get("max_expansions", 2),
        max_expansions_per_token=qr.get("max_expansions_per_token", 1),
        lowercase=qr.get("lowercase", True),
        prf_top_k=qr.get("prf_top_k", 10),
        prf_expansion_size=qr.get("prf_expansion_size", 5),
        prf_alpha=qr.get("prf_alpha", 0.7),
        prf_beta=qr.get("prf_beta", 0.3),
        prf_min_term_frequency=qr.get("prf_min_term_frequency", 2),
        prf_min_idf=qr.get("prf_min_idf", 1.0),
        prf_max_query_growth_ratio=qr.get("prf_max_query_growth_ratio", 1.5),
        prf_enabled_models=tuple(qr.get("prf_enabled_models", ("tfidf", "bm25", "hybrid"))),
        prf_fallback_to_original=qr.get("prf_fallback_to_original", True),
        embedding_expansion_size=qr.get("embedding_expansion_size", 3),
        embedding_neighbor_pool=qr.get("embedding_neighbor_pool", 20),
        embedding_max_query_growth_ratio=qr.get(
            "embedding_max_query_growth_ratio", 1.5
        ),
        embedding_min_relative_similarity=qr.get(
            "embedding_min_relative_similarity", 0.7
        ),
        embedding_fallback_to_original=qr.get("embedding_fallback_to_original", True),
    )


def _refinement_options_active(
    search_mode: SearchMode,
    options: RefinementOptions,
) -> bool:
    """True when at least one UI refinement toggle is on for this search mode."""
    if search_mode == "enhanced":
        return (
            options.spell_correction
            or options.enable_wordnet
            or options.enable_embedding
            or options.enable_prf
        )
    return options.spell_correction


def _finalize_refinement_trace(
    query_text: str,
    *,
    refinement_cfg: RefinementConfig,
    pre_refined: Any | None = None,
    final_refined: Any | None = None,
    existing_trace: dict[str, Any] | None = None,
) -> dict[str, Any]:
    trace = existing_trace or build_refinement_trace(
        query_text,
        pre_refined=pre_refined,
        final_refined=final_refined,
    )
    trace = enrich_trace_expansion_stages(trace, refinement_cfg)
    if refinement_cfg.enable_spell_correction:
        from query_refinement.spell_corrector import EnglishLexicon

        if not EnglishLexicon.is_ready():
            trace["spell_lexicon_warning"] = (
                "Spell correction is unavailable because the English word list "
                "could not be loaded. Install nltk and allow internet on first run."
            )
    return trace


def _refinement_payload(
    refined: Any,
    *,
    trace: dict[str, Any] | None = None,
) -> dict[str, Any]:
    payload = {
        "original": refined.original.text,
        "refined": refined.query.text,
        "changed": refined.original.text != refined.query.text,
        "steps": [
            {"name": step.name, "before": step.before, "after": step.after}
            for step in refined.steps
            if step.before != step.after
        ],
    }
    if trace is not None:
        payload["trace"] = trace
    return payload


def run_interactive_search(
    session: IndexedSession,
    query_text: str,
    *,
    top_k: int,
    search_mode: SearchMode,
    refinement_options: RefinementOptions,
) -> tuple[list[SearchResult], dict[str, Any]]:
    """Execute one interactive search using the runtime query path."""
    from pipeline.refinement_execution import execute_enhanced_query
    from runtime.prf_mode import should_run_prf_orchestration

    original_query = query_text.strip()
    if not original_query:
        raise ValueError("Query text is required.")

    refinement_cfg = refinement_config_for_search(search_mode, refinement_options)
    model = session.runtime_cfg.model
    refinement_cfg, prf_state = apply_prf_support_to_config(
        refinement_cfg, model, session.preprocessing
    )
    refiner = create_query_refiner(refinement_cfg)
    query = Query(query_id="web_query", text=original_query)

    runtime_context = None
    prf_context = None
    if search_mode == "enhanced" and (
        refinement_cfg.embedding_expansion_enabled()
        or refinement_cfg.prf_expansion_enabled()
    ):
        runtime_context, prf_context = build_refinement_runtime_context(
            refinement_config=refinement_cfg,
            model_name=model,
            retriever=session.retriever,
            documents=session.doc_map,
            preprocessing=session.preprocessing,
            engine=session.engine,
        )

    prf_active = should_run_prf_orchestration(prf_state, prf_context)
    outcome = execute_enhanced_query(
        query,
        refiner=refiner,
        search=lambda text, k: session.engine.search(text, model=model, top_k=k),
        top_k=top_k,
        runtime_context=runtime_context,
        prf_context=prf_context,
        prf_pipeline_active=prf_active,
    )
    ranked = session.ranker.rank(outcome.ranked_results)
    refined_source = outcome.refined or outcome.pre_refined
    search_query = (
        refined_source.query.text if refined_source is not None else original_query
    )
    refinement_payload = None
    if refined_source is not None and _refinement_options_active(
        search_mode, refinement_options
    ):
        trace = _finalize_refinement_trace(
            original_query,
            refinement_cfg=refinement_cfg,
            pre_refined=outcome.pre_refined,
            final_refined=outcome.refined,
            existing_trace=outcome.refinement_trace,
        )
        refinement_payload = _refinement_payload(
            refined_source,
            trace=trace,
        )

    skip_note = format_prf_skip_note(prf_state)
    meta = {
        "query": original_query,
        "search_query": search_query,
        "refinement": refinement_payload,
        "search_mode": search_mode,
        "enable_wordnet": refinement_options.enable_wordnet,
        "enable_embedding": refinement_options.enable_embedding,
        "enable_prf": refinement_options.enable_prf,
        "prf": prf_state.to_metadata(),
        "prf_skip_note": skip_note,
        "model": model,
        "dataset": session.runtime_cfg.dataset_name,
        "enriched_results": enrich_search_results(ranked, session.document_resolver),
        "runtime_settings": {
            "bm25_k1": session.runtime_cfg.bm25_k1,
            "bm25_b": session.runtime_cfg.bm25_b,
            "hybrid_mode": session.runtime_cfg.hybrid_mode,
            "hybrid_fusion": session.runtime_cfg.hybrid_fusion,
            "hybrid_candidate_factor": session.runtime_cfg.hybrid_candidate_factor,
            "hybrid_rrf_k": session.runtime_cfg.hybrid_rrf_k,
        },
    }
    return ranked, meta


def preview_refinement(
    query_text: str,
    search_mode: SearchMode,
    options: RefinementOptions,
    *,
    session: IndexedSession | None = None,
) -> dict[str, Any]:
    """Preview refinement without executing retrieval (or with session context)."""
    if not query_text.strip():
        return {
            "original": query_text,
            "refined": query_text,
            "changed": False,
            "steps": [],
            "trace": build_refinement_trace(query_text),
        }

    refinement_cfg = refinement_config_for_search(search_mode, options)
    if session is not None:
        refinement_cfg, _ = apply_prf_support_to_config(
            refinement_cfg, session.runtime_cfg.model, session.preprocessing
        )

    refiner = create_query_refiner(refinement_cfg)
    query = Query(query_id="preview", text=query_text)

    runtime_context = None
    if session is not None and (
        refinement_cfg.embedding_expansion_enabled()
        or refinement_cfg.prf_expansion_enabled()
    ):
        runtime_context, _ = build_refinement_runtime_context(
            refinement_config=refinement_cfg,
            model_name=session.runtime_cfg.model,
            retriever=session.retriever,
            documents=session.doc_map,
            preprocessing=session.preprocessing,
            engine=session.engine,
        )
        if refinement_cfg.prf_expansion_enabled():
            from pipeline.refinement_execution import context_without_prf_feedback

            runtime_context = context_without_prf_feedback(runtime_context)

    result = refiner.refine(query, context=runtime_context)
    trace = _finalize_refinement_trace(
        query_text,
        refinement_cfg=refinement_cfg,
        pre_refined=result,
    )
    payload = _refinement_payload(result, trace=trace)
    payload["trace"] = trace
    return payload
