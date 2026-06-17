"""Single entry point for the IR system."""

from __future__ import annotations

import config
from evaluation.evaluation_service import EvaluationService
from pipeline.search_pipeline import SearchPipeline, create_default_pipeline
from ranking.ranking_service import RankingService
from ranking.score_ranker import ScoreRanker
from retrieval.stub_retriever import StubRetriever
from search_engine.search_service import SearchEngine
from utils.contract_validation import validate_all_contracts


def demo_search_engine_router() -> None:
    """Minimal sanity check for dynamic retriever registration and routing."""
    engine = SearchEngine()
    engine.register("tfidf", StubRetriever(model_name="tfidf"))

    results = engine.search("router sanity check", model="tfidf", top_k=3)
    print(f"SearchEngine router: {len(results)} result(s) via model 'tfidf'")
    if results:
        first = results[0]
        print(
            f"  top result: doc_id={first.doc_id}, score={first.score}, "
            f"rank={first.rank}, model={first.model}"
        )


def demo_ranking_service() -> None:
    """Minimal sanity check for the ranking service layer."""
    raw_results = StubRetriever(model_name="tfidf").search("ranking check", top_k=3)
    # Simulate unsorted retrieval output with incorrect ranks.
    shuffled = list(reversed(raw_results))

    ranking_service = RankingService(ranker=ScoreRanker())
    ranked = ranking_service.rank(shuffled)

    print(f"RankingService: {len(ranked)} result(s) ranked")
    if ranked:
        first = ranked[0]
        print(
            f"  top result: doc_id={first.doc_id}, score={first.score}, "
            f"rank={first.rank}, model={first.model}"
        )


def demo_evaluation_service() -> None:
    """Minimal sanity check for the evaluation service layer."""
    from utils.schemas import SearchResult

    run_results = {
        "q1": [
            SearchResult(doc_id="doc_a", score=3.0, rank=1, model="tfidf"),
            SearchResult(doc_id="doc_b", score=2.0, rank=2, model="tfidf"),
            SearchResult(doc_id="doc_c", score=1.0, rank=3, model="tfidf"),
        ]
    }
    qrels = {
        "q1": {"doc_a": 1, "doc_b": 0, "doc_d": 1},
    }

    service = EvaluationService()
    metrics = service.evaluate(run_results, qrels, k=2)
    print(f"EvaluationService: {len(metrics)} metric(s) computed")
    for name, value in metrics.items():
        print(f"  {name}: {value:.4f}")


def demo_query_refinement() -> None:
    """Minimal sanity check for Level-1/2 query refinement."""
    from query_refinement.query_refiner import RefinementConfig, create_query_refiner
    from utils.schemas import Query

    refiner = create_query_refiner()
    sample = Query(query_id="q_demo", text="What is non controlling interes in retreival?")
    result = refiner.refine(sample)

    print(f"QueryRefiner (Level 1 defaults): changed={result.changed}")
    print(f"  original: {result.original.text!r}")
    print(f"  refined:  {result.query.text!r}")
    if result.steps:
        print(f"  steps: {', '.join(step.name for step in result.steps)}")

    level2 = create_query_refiner(
        refinement_config=RefinementConfig(
            enable_spell_correction=True,
            enable_synonym_expansion=True,
            synonym_source="static",
            enable_rewriting=True,
            max_expansions=2,
            lowercase=True,
        )
    )
    level2_sample = Query(query_id="q_level2", text="search for document information")
    level2_result = level2.refine(level2_sample)
    print(f"QueryRefiner (Level 2 static): changed={level2_result.changed}")
    print(f"  original: {level2_result.original.text!r}")
    print(f"  refined:  {level2_result.query.text!r}")
    if level2_result.notes:
        print(f"  notes: {', '.join(level2_result.notes)}")


def main() -> None:
    """Run contract validation and a minimal end-to-end pipeline check."""
    print("IR Project — contract validation")
    validate_all_contracts()
    print("All day-1 contracts validated.")
    print()

    print("IR Project — SearchEngine router")
    demo_search_engine_router()
    print()

    print("IR Project — Ranking service")
    demo_ranking_service()
    print()

    print("IR Project — Evaluation service")
    demo_evaluation_service()
    print()

    print("IR Project — Query refinement")
    demo_query_refinement()
    print()

    print("IR Project — end-to-end pipeline")
    print(f"Dataset: {config.DATASET_NAME}")
    print(f"Default model: {config.MODEL_NAMES['tfidf']}")
    print()

    pipeline: SearchPipeline = create_default_pipeline()
    result = pipeline.run()

    print()
    print("Pipeline completed successfully.")
    print(f"Model used: {result.model}")
    print(f"Ranked results: {len(result.ranked_results)}")
    print(f"Metrics keys: {', '.join(result.metrics.keys())}")


if __name__ == "__main__":
    main()
