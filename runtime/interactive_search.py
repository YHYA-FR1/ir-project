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
from ranking.ranking_service import RankingService
from ranking.score_ranker import ScoreRanker
from runtime.engine_runtime import build_retriever, execute_query_search
from runtime.prf_mode import (
    apply_prf_support_to_config,
    build_prf_context_for_model,
    format_prf_skip_note,
    resolve_doc_text_from_resolver,
    resolve_prf_runtime_state,
    should_run_prf_orchestration,
)
from runtime.document_resolution import (
    DocumentResolutionLayer,
    create_document_resolution_layer,
)
from runtime.runtime_mode import RuntimeConfig
from search_engine.search_service import SearchEngine
from utils.schemas import Document, Query, SearchResult


SearchMode = Literal["basic", "enhanced"]


@dataclass
class RefinementOptions:
    """Search-time refinement toggles collected by the UI."""

    spell_correction: bool = True
    synonym_expansion: bool = False
    query_reformulation: bool = True
    enable_prf: bool = False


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


def build_indexed_session(
    runtime_cfg: RuntimeConfig,
    documents: list[Document],
    *,
    preprocessing_mode: str = "integrated",
) -> IndexedSession:
    """Build retriever + ``SearchEngine`` using the runtime factory."""
    preprocessing = create_preprocessing_manager(preprocessing_mode)
    document_resolver = create_document_resolution_layer(
        dataset_name=runtime_cfg.dataset_name,
        documents=documents,
    )
    retriever = build_retriever(
        runtime_cfg.model,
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
        runtime_cfg=runtime_cfg,
        preprocessing_mode=preprocessing_mode,
    )
    engine = SearchEngine(retrievers={runtime_cfg.model: retriever})
    profile = preprocessing.profile_label_for_model(runtime_cfg.model)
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
            enable_spell_correction=False,
            enable_synonym_expansion=False,
            enable_rewriting=False,
            enable_prf=False,
            enable_wordnet_expansion=False,
            enable_embedding_expansion=False,
            lowercase=qr.get("lowercase", True),
        )

    return RefinementConfig(
        enable_spell_correction=options.spell_correction,
        enable_synonym_expansion=options.synonym_expansion,
        synonym_source=qr.get("synonym_source", "static"),
        enable_rewriting=options.query_reformulation,
        enable_prf=options.enable_prf,
        enable_wordnet_expansion=qr.get("enable_wordnet_expansion", False),
        enable_embedding_expansion=qr.get("enable_embedding_expansion", False),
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
        prf_enabled_models=tuple(qr.get("prf_enabled_models", ("tfidf", "bm25"))),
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


def _refinement_payload(refined: Any) -> dict[str, Any]:
    return {
        "original": refined.original.text,
        "refined": refined.query.text,
        "changed": refined.original.text != refined.query.text,
        "steps": [
            {"name": step.name, "before": step.before, "after": step.after}
            for step in refined.steps
            if step.before != step.after
        ],
    }


def run_interactive_search(
    session: IndexedSession,
    query_text: str,
    *,
    top_k: int,
    search_mode: SearchMode,
    refinement_options: RefinementOptions,
) -> tuple[list[SearchResult], dict[str, Any]]:
    """Execute one interactive search using the runtime query path."""
    from pipeline.prf_orchestration import orchestrate_prf_search

    original_query = query_text.strip()
    if not original_query:
        raise ValueError("Query text is required.")

    refinement_cfg = refinement_config_for_search(search_mode, refinement_options)
    refiner = create_query_refiner(refinement_cfg)
    model = session.runtime_cfg.model
    query = Query(query_id="web_query", text=original_query)

    refinement_payload: dict[str, Any] | None = None
    search_query = original_query

    prf_state = resolve_prf_runtime_state(
        refinement_cfg, model, session.preprocessing
    )
    prf_context = None
    if prf_state.pipeline_active:
        prf_context = build_prf_context_for_model(
            model_name=model,
            retriever=session.retriever,
            preprocessing=session.preprocessing,
            resolve_doc_text=resolve_doc_text_from_resolver(session.document_resolver),
        )
    prf_active = should_run_prf_orchestration(prf_state, prf_context)

    if prf_active and prf_context is not None:
        orchestrated = orchestrate_prf_search(
            query,
            query_refiner=refiner,
            retriever=session.retriever,
            prf_context=prf_context,
            top_k=top_k,
            search=lambda text, k: session.engine.search(
                text, model=model, top_k=k
            ),
        )
        ranked = session.ranker.rank(orchestrated.final_results)
        refinement_payload = _refinement_payload(orchestrated.refined)
        refinement_payload["prf"] = {
            **prf_state.to_metadata(),
            "second_pass_executed": orchestrated.second_pass_executed,
            "requires_second_search": orchestrated.requires_second_search,
        }
        search_query = orchestrated.refined.query.text
    else:
        ranked = execute_query_search(
            query,
            model=model,
            top_k=top_k,
            engine=session.engine,
            query_refiner=refiner,
            ranker=session.ranker,
            retriever=session.retriever,
            prf_context=None,
            prf_state=prf_state,
        )
        if search_mode == "enhanced":
            refined = refiner.refine(query)
            refinement_payload = _refinement_payload(refined)
            search_query = refined.query.text
        else:
            search_query = original_query

    from runtime.result_enrichment import enrich_search_results

    skip_note = format_prf_skip_note(prf_state)
    meta = {
        "query": original_query,
        "search_query": search_query,
        "refinement": refinement_payload,
        "search_mode": search_mode,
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
) -> dict[str, Any]:
    """Preview refinement without requiring an indexed session."""
    if search_mode != "enhanced" or not query_text.strip():
        return {
            "original": query_text,
            "refined": query_text,
            "changed": False,
            "steps": [],
        }

    refiner = create_query_refiner(refinement_config_for_search(search_mode, options))
    result = refiner.refine(Query(query_id="preview", text=query_text))
    return _refinement_payload(result)
