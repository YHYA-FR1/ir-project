"""Lightweight contract validation for day-1 integration checks."""

from __future__ import annotations

import config
from evaluation.evaluation_service import EvaluationService
from ranking.base_ranker import Ranker as RankingRanker
from ranking.ranking_service import RankingService
from ranking.score_ranker import ScoreRanker
from retrieval.base import BaseRetriever, Retriever
from retrieval.stub_retriever import StubRetriever
from search_engine.search_service import (
    EmptyRegistryError,
    InvalidRetrieverError,
    RetrieverNotFoundError,
    SearchEngine,
)
from query_refinement.query_refiner import RefinementConfig, create_query_refiner
from utils.schemas import Document, Qrels, Query, SearchResult


def example_document() -> Document:
    """Minimal Document instantiation proving the frozen contract."""
    return Document(doc_id="doc_example", text="sample document text", title=None)


def example_search_result() -> SearchResult:
    """Minimal SearchResult instantiation proving the frozen contract."""
    return SearchResult(doc_id="doc_example", score=1.0, rank=1, model="tfidf")


def validate_retriever_contract(retriever: BaseRetriever) -> None:
    """Verify a retriever follows the frozen search signature."""
    if not isinstance(retriever, Retriever):
        raise TypeError(f"{type(retriever).__name__} does not satisfy Retriever protocol")

    results = retriever.search("contract validation query", top_k=3)
    if not isinstance(results, list):
        raise TypeError("search() must return list[SearchResult]")

    for item in results:
        if not isinstance(item, SearchResult):
            raise TypeError("Each search result must be a SearchResult instance")
        if not isinstance(item.doc_id, str):
            raise TypeError("SearchResult.doc_id must be str")
        if not isinstance(item.score, float):
            raise TypeError("SearchResult.score must be float")
        if not isinstance(item.rank, int):
            raise TypeError("SearchResult.rank must be int")
        if not isinstance(item.model, str):
            raise TypeError("SearchResult.model must be str")


def validate_search_engine_wiring() -> None:
    """Verify SearchEngine delegates to a retriever with the agreed signature."""
    retriever = StubRetriever(model_name="tfidf")
    engine = SearchEngine(retrievers={"tfidf": retriever})
    results = engine.search("engine wiring check", model="tfidf", top_k=2)

    if not results:
        raise ValueError("SearchEngine must return results from a compliant retriever")
    validate_retriever_contract(retriever)


def validate_search_engine_registry() -> None:
    """Verify dynamic registration and router error handling."""
    engine = SearchEngine()
    try:
        engine.search("registry check")
    except EmptyRegistryError:
        pass
    else:
        raise ValueError("SearchEngine must raise EmptyRegistryError on empty registry")

    engine.register("tfidf", StubRetriever(model_name="tfidf"))
    try:
        engine.search("registry check", model="bm25")
    except RetrieverNotFoundError:
        pass
    else:
        raise ValueError("SearchEngine must raise RetrieverNotFoundError for unknown model")

    try:
        engine.register("", StubRetriever(model_name="tfidf"))
    except InvalidRetrieverError:
        pass
    else:
        raise ValueError("SearchEngine must raise InvalidRetrieverError for empty name")


def validate_ranking_contract() -> None:
    """Verify ranking service assigns stable ranks without mutating input."""
    raw = [
        SearchResult(doc_id="doc_b", score=2.0, rank=99, model="tfidf"),
        SearchResult(doc_id="doc_a", score=3.0, rank=99, model="tfidf"),
        SearchResult(doc_id="doc_c", score=2.0, rank=99, model="tfidf"),
    ]
    original_ranks = [result.rank for result in raw]

    ranker = ScoreRanker()
    if not isinstance(ranker, RankingRanker):
        raise TypeError("ScoreRanker must satisfy Ranker protocol")

    ranked = RankingService(ranker=ranker).rank(raw)

    if original_ranks != [99, 99, 99]:
        raise ValueError("Ranking must not mutate input results in place")

    if not ranked:
        raise ValueError("Ranking must return results for non-empty input")

    if ranked[0].doc_id != "doc_a" or ranked[0].rank != 1:
        raise ValueError("Ranking must order by descending score")

    if ranked[1].doc_id != "doc_b" or ranked[2].doc_id != "doc_c":
        raise ValueError("Tied scores must break deterministically by doc_id")

    if RankingService(ranker=ranker).rank([]) != []:
        raise ValueError("Ranking must handle empty input safely")


def validate_evaluation_contract() -> None:
    """Verify evaluation service computes deterministic metric outputs."""
    run_results = {
        "q1": [
            SearchResult(doc_id="doc_a", score=3.0, rank=1, model="tfidf"),
            SearchResult(doc_id="doc_b", score=2.0, rank=2, model="tfidf"),
        ]
    }
    qrels: Qrels = {"q1": {"doc_a": 1, "doc_d": 1}}

    service = EvaluationService()
    metrics = service.evaluate(run_results, qrels, k=2)

    expected_keys = {"precision_at_k", "recall_at_k", "map_at_k", "ndcg_at_k"}
    if set(metrics.keys()) != expected_keys:
        raise ValueError(f"Evaluation must return keys {expected_keys}")

    if metrics["precision_at_k"] != 0.5:
        raise ValueError("Precision@K contract check failed")

    if metrics["recall_at_k"] != 0.5:
        raise ValueError("Recall@K contract check failed")

    if service.evaluate({}, {}, k=10)["precision_at_k"] != 0.0:
        raise ValueError("Evaluation must handle empty inputs safely")


def validate_query_refinement_contract() -> None:
    """Verify Level-1/2 query refinement is deterministic and fails safe."""
    refiner = create_query_refiner()
    original = Query(query_id="q_refine", text="teh serach for informtion")
    result = refiner.refine(original)

    if not isinstance(result.original, Query) or not isinstance(result.query, Query):
        raise TypeError("Refinement must preserve Query contract")

    if result.original.text != original.text:
        raise ValueError("Refinement must preserve the original query text")

    if result.original.query_id != original.query_id:
        raise ValueError("Refinement must preserve query_id")

    if not result.changed:
        raise ValueError("Spell correction contract check failed")

    if "teh" in result.query.text or "serach" in result.query.text:
        raise ValueError("Spell correction should replace known typos")

    empty = refiner.refine(Query(query_id="empty", text="   "))
    if empty.changed or empty.query.text.strip():
        raise ValueError("Empty query must remain safe and unchanged")

    disabled = create_query_refiner(
        refinement_config=RefinementConfig(
            enable_spell_correction=False,
            enable_synonym_expansion=False,
            enable_rewriting=False,
            lowercase=False,
        )
    )
    unchanged = disabled.refine(Query(query_id="q2", text="Exact Query"))
    if unchanged.changed:
        raise ValueError("Disabled refiner must pass text through unchanged")

    with_synonyms = create_query_refiner(
        refinement_config=RefinementConfig(
            enable_spell_correction=False,
            enable_synonym_expansion=True,
            enable_rewriting=False,
            lowercase=True,
            max_expansions=1,
        )
    )
    expanded = with_synonyms.refine(Query(query_id="q3", text="search documents"))
    if "retrieval" not in expanded.query.text and "lookup" not in expanded.query.text:
        raise ValueError("Synonym expansion should append curated synonyms when enabled")

    from preprocessing.validation import (
        validate_preprocessing_consistency,
        validate_preprocessing_symmetry,
        validate_profile_routing,
    )
    from preprocessing.preprocessing_manager import create_preprocessing_manager

    validate_preprocessing_consistency()
    validate_profile_routing()
    validate_preprocessing_symmetry(create_preprocessing_manager("evaluation"))


def validate_fusion_architecture() -> None:
    """Verify hybrid fusion has a single canonical implementation path."""
    from retrieval.hybrid_contract import (
        assert_canonical_fusion_owner,
        assert_hybrid_retriever_routes_fusion,
        verify_rrf_is_rank_based,
        verify_weighted_normalizes_per_list,
    )
    from retrieval.hybrid_retriever import fuse_rrf, fuse_weighted

    assert_canonical_fusion_owner()
    assert_hybrid_retriever_routes_fusion()

    bm25_results = [
        SearchResult(doc_id="a", score=3.0, rank=1, model="bm25"),
        SearchResult(doc_id="b", score=2.0, rank=2, model="bm25"),
    ]
    embedding_results = [
        SearchResult(doc_id="b", score=0.9, rank=1, model="embedding"),
        SearchResult(doc_id="c", score=0.8, rank=2, model="embedding"),
    ]
    result_lists = {"bm25": bm25_results, "embedding": embedding_results}

    canonical = fuse_rrf(result_lists, model_name="hybrid")
    from ranking.fusion_ranker import FusionRanker

    shim = FusionRanker(strategy="rrf").fuse_rrf(result_lists, model_name="hybrid")

    if canonical != shim:
        raise ValueError("FusionRanker shim must delegate to hybrid_retriever.fuse_rrf")

    weighted = fuse_weighted(result_lists, model_name="hybrid")
    shim_weighted = FusionRanker(strategy="weighted").fuse_weighted(
        result_lists,
        model_name="hybrid",
    )
    if weighted != shim_weighted:
        raise ValueError(
            "FusionRanker shim must delegate to hybrid_retriever.fuse_weighted"
        )

    if not verify_rrf_is_rank_based(result_lists):
        raise ValueError("RRF must be rank-based and invariant to raw score scale")

    if not verify_weighted_normalizes_per_list(result_lists):
        raise ValueError("Weighted fusion must min-max normalize per retriever list")


def validate_ui_runtime_wiring() -> None:
    """Verify UI index settings map to runtime config and refinement toggles."""
    from runtime.interactive_search import (
        RefinementOptions,
        refinement_config_for_search,
        runtime_config_from_index_settings,
    )

    cfg = runtime_config_from_index_settings(
        dataset=config.DATASET_NAME,
        model=config.MODEL_NAMES["hybrid"],
        doc_limit=100,
        bm25_k1=1.9,
        bm25_b=0.65,
        hybrid_mode="serial",
        fusion_strategy="weighted",
        hybrid_candidate_factor=4,
        rrf_k=42,
    )
    if cfg.hybrid_mode != "serial" or cfg.bm25_k1 != 1.9:
        raise ValueError("UI runtime config mapping failed")

    basic = refinement_config_for_search("basic", RefinementOptions(enable_prf=True))
    enhanced = refinement_config_for_search(
        "enhanced",
        RefinementOptions(enable_prf=True),
    )
    if basic.enable_prf:
        raise ValueError("Basic search must not enable PRF")
    if not enhanced.enable_prf:
        raise ValueError("Enhanced search must honor PRF toggle")


def validate_runtime_evaluation_export() -> None:
    """Verify runtime evaluation artifacts can be written in benchmark style."""
    import json
    import tempfile
    from pathlib import Path

    from evaluation.report import RuntimeEvaluationArtifact

    metrics = {
        "precision_at_k": 0.5,
        "recall_at_k": 0.5,
        "map_at_k": 0.4,
        "ndcg_at_k": 0.6,
    }
    artifact = RuntimeEvaluationArtifact.from_runtime_run(
        mode="evaluation",
        dataset_name=config.DATASET_NAME,
        model="tfidf",
        doc_limit=10,
        query_limit=5,
        top_k=10,
        documents_indexed=10,
        queries_evaluated=5,
        queries_with_qrels=5,
        failed_queries=0,
        metrics=metrics,
        timestamp="contract-check",
    )
    with tempfile.TemporaryDirectory() as tmp:
        paths = artifact.save(Path(tmp))
        payload = json.loads(paths["json"].read_text(encoding="utf-8"))
        if payload["metrics"] != metrics:
            raise ValueError("Exported metrics must match runtime evaluation output")


def validate_index_cache_roundtrip() -> None:
    """Verify lexical index cache metadata and BM25 save/load roundtrip."""
    import tempfile
    from pathlib import Path

    from indexing.bm25_index import BM25Index
    from indexing.index_cache import IndexCacheKey, metadata_matches, write_metadata
    from utils.schemas import Document

    docs = [
        Document(doc_id="d1", text="alpha beta"),
        Document(doc_id="d2", text="gamma delta"),
    ]
    tokens = [doc.text.lower().split() for doc in docs]
    index = BM25Index(k1=1.5, b=0.75)
    index.build(docs, tokens)
    scores = index.get_scores(["alpha"])

    with tempfile.TemporaryDirectory() as tmp:
        cache_dir = Path(tmp)
        index.save(cache_dir)
        key = make_cache_key(
            model="bm25",
            dataset_name=config.DATASET_NAME,
            documents=docs,
            preprocessing=create_preprocessing_manager("integrated"),
            bm25_k1=1.5,
            bm25_b=0.75,
        )
        write_metadata(cache_dir, key)
        from indexing.artifact_io import write_artifact_manifest
        from indexing.index_cache import artifact_files_for_model

        write_artifact_manifest(
            cache_dir,
            artifact_files_for_model(cache_dir, config.MODEL_NAMES["bm25"]),
        )
        if not metadata_matches(cache_dir, key):
            raise ValueError("Cache metadata roundtrip failed")

        loaded = BM25Index()
        loaded.load(cache_dir)
        if loaded.get_scores(["alpha"]) != scores:
            raise ValueError("Loaded BM25 index must reproduce scores")


def validate_prf_runtime_mode() -> None:
    """Verify explicit PRF toggles, pipeline gating, and unsupported-model reporting."""
    from preprocessing.preprocessing_manager import create_preprocessing_manager
    from runtime.prf_mode import (
        apply_prf_support_to_config,
        format_prf_skip_note,
        format_prf_status_line,
        refinement_config_for_runtime,
        refinement_config_from_defaults,
        resolve_prf_runtime_state,
        should_run_prf_orchestration,
    )
    from runtime.runtime_mode import RuntimeConfig

    preprocessing = create_preprocessing_manager("integrated")

    off_cfg = RuntimeConfig(mode="integrated", enable_prf=False)
    off_refinement = refinement_config_for_runtime(off_cfg)
    if off_refinement.prf_expansion_enabled():
        raise ValueError("PRF must be off when RuntimeConfig.enable_prf=False")

    off_state = resolve_prf_runtime_state(off_refinement, "tfidf", preprocessing)
    if off_state.pipeline_active:
        raise ValueError("PRF pipeline must be inactive when disabled")
    if "inactive" not in format_prf_status_line(off_state).lower():
        raise ValueError("Disabled PRF status line must mention inactive")

    on_cfg = RuntimeConfig(mode="integrated", enable_prf=True, model="tfidf")
    on_refinement = refinement_config_for_runtime(on_cfg)
    if not on_refinement.prf_expansion_enabled():
        raise ValueError("PRF must be on when RuntimeConfig.enable_prf=True")

    on_state = resolve_prf_runtime_state(on_refinement, "tfidf", preprocessing)
    if not on_state.pipeline_active:
        raise ValueError("PRF pipeline must be active for tfidf when enabled")

    emb_state = resolve_prf_runtime_state(on_refinement, "embedding", preprocessing)
    if emb_state.pipeline_active:
        raise ValueError("PRF pipeline must not be active for embedding model")
    skip = format_prf_skip_note(emb_state)
    if not skip or "embedding" not in skip.lower():
        raise ValueError("Unsupported embedding PRF must produce explicit skip message")

    adjusted, adj_state = apply_prf_support_to_config(
        on_refinement, "embedding", preprocessing
    )
    if adjusted.prf_expansion_enabled():
        raise ValueError("apply_prf_support_to_config must disable PRF for embedding")
    if adj_state.pipeline_active:
        raise ValueError("Adjusted state must not mark pipeline active for embedding")

    if should_run_prf_orchestration(off_state, None):
        raise ValueError("should_run_prf_orchestration must be False when disabled")

    defaults = refinement_config_from_defaults()
    if defaults.prf_expansion_enabled():
        raise ValueError("Default refinement config must keep PRF off (opt-in)")


def validate_all_contracts() -> None:
    """Run all day-1 contract checks."""
    doc = example_document()
    result = example_search_result()

    if doc.title is not None and not isinstance(doc.title, str):
        raise TypeError("Document.title must be str or None")

    if result.rank != 1:
        raise ValueError("Example SearchResult contract check failed")

    validate_retriever_contract(StubRetriever(model_name="tfidf"))
    validate_search_engine_wiring()
    validate_search_engine_registry()
    validate_ranking_contract()
    validate_fusion_architecture()
    validate_ui_runtime_wiring()
    validate_runtime_evaluation_export()
    validate_index_cache_roundtrip()
    validate_prf_runtime_mode()
    validate_evaluation_contract()
    validate_query_refinement_contract()
