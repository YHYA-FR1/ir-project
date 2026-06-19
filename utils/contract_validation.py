"""Lightweight contract validation for day-1 integration checks."""

from __future__ import annotations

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
from query_refinement.validation import validate_level2_synonym_expansion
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

    validate_level2_synonym_expansion()
    from preprocessing.validation import (
        validate_preprocessing_consistency,
        validate_preprocessing_symmetry,
        validate_profile_routing,
    )
    from preprocessing.preprocessing_manager import create_preprocessing_manager

    validate_preprocessing_consistency()
    validate_profile_routing()
    validate_preprocessing_symmetry(create_preprocessing_manager("evaluation"))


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
    validate_evaluation_contract()
    validate_query_refinement_contract()
