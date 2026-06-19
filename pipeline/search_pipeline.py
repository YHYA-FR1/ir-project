"""End-to-end search pipeline orchestration."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional, Protocol, runtime_checkable

import config
from dataset.loader import load_dataset, peek_first_samples
from evaluation.evaluation_service import EvaluationService
from preprocessing.text_preprocessor import Preprocessor
from query_refinement.query_refiner import QueryRefinerService, create_query_refiner
from ranking.ranking_service import RankingService
from ranking.score_ranker import ScoreRanker
from retrieval.base import BaseRetriever
from retrieval.stub_retriever import StubRetriever
from search_engine.search_service import SearchEngine
from utils.schemas import Document, Qrels, Query, RunResults, SearchResult, Tokens


@dataclass
class PipelineResult:
    """Typed output from a single pipeline execution."""

    dataset_name: str
    sample_document: Optional[Document]
    sample_query: Optional[Query]
    sample_qrel: Optional[Qrels]
    preprocessed_doc_tokens: Tokens
    preprocessed_query_tokens: Tokens
    refined_query: str
    search_results: list[SearchResult]
    ranked_results: list[SearchResult]
    metrics: dict[str, float]
    model: str


@runtime_checkable
class Pipeline(Protocol):
    """Contract for end-to-end search pipelines."""

    def run(self) -> PipelineResult:
        """Execute the full search pipeline."""
        ...


@dataclass
class SearchPipeline:
    """Orchestrates loader, preprocessing, refinement, search, ranking, and evaluation.

    All services are injected so each team member can replace their module
    independently without changing the public orchestration shape.
    """

    preprocessor: Preprocessor
    query_refiner: QueryRefinerService
    search_engine: SearchEngine
    ranking_service: RankingService
    evaluator: EvaluationService
    model: str = config.MODEL_NAMES["tfidf"]
    top_k: int = config.DEFAULT_TOP_K
    dataset_name: str = config.DATASET_NAME

    def run(self) -> PipelineResult:
        """Execute the minimal end-to-end pipeline flow."""
        self._trace("1. Dataset Loader")
        try:
            dataset = load_dataset(self.dataset_name)
            handle_name = type(dataset).__name__
        except Exception:
            handle_name = "unavailable"
        samples = peek_first_samples(self.dataset_name)
        self._trace(f"   dataset handle: {handle_name}")
        self._trace_sample("document", samples.document)
        self._trace_sample("query", samples.query)
        self._trace_qrel(samples.qrel)

        sample_query_text = samples.query.text if samples.query else "sample query"
        sample_doc_text = samples.document.text if samples.document else "sample document"

        self._trace("2. Preprocessing")
        preprocessed_doc_tokens = self.preprocessor.preprocess(sample_doc_text)
        preprocessed_query_tokens = self.preprocessor.preprocess(sample_query_text)
        self._trace(f"   doc tokens: {preprocessed_doc_tokens[:5]}")
        self._trace(f"   query tokens: {preprocessed_query_tokens[:5]}")

        self._trace("3. Query Refinement")
        sample_query = samples.query or Query(
            query_id="sample_query",
            text=sample_query_text,
        )
        refinement = self.query_refiner.refine(sample_query)
        refined_query = refinement.query.text
        self._trace(f"   refined query: {refined_query!r}")
        if refinement.changed:
            step_names = ", ".join(step.name for step in refinement.steps)
            self._trace(f"   refinement steps: {step_names}")

        self._trace("4. Search Engine -> Retriever")
        search_results = self.search_engine.search(
            refined_query,
            model=self.model,
            top_k=self.top_k,
        )
        self._trace(f"   retrieved: {len(search_results)} result(s)")

        self._trace("5. Ranking")
        ranked_results = self.ranking_service.rank(search_results)
        self._trace(f"   ranked: {len(ranked_results)} result(s)")
        if ranked_results:
            top = ranked_results[0]
            self._trace(
                f"   top: doc_id={top.doc_id}, score={top.score}, rank={top.rank}"
            )

        self._trace("6. Evaluation")
        run_results = self._build_run_results(samples.query, ranked_results)
        # Sanity-check mode: do not evaluate against debug peek qrels (partial/misleading).
        qrels: Qrels = {}
        metrics = self.evaluator.evaluate(run_results, qrels, k=self.top_k)
        self._trace(f"   metrics: {metrics}")

        self._trace("7. UI")
        self._trace("   UI stage reserved for future implementation")

        return PipelineResult(
            dataset_name=self.dataset_name,
            sample_document=samples.document,
            sample_query=samples.query,
            sample_qrel=samples.qrel,
            preprocessed_doc_tokens=preprocessed_doc_tokens,
            preprocessed_query_tokens=preprocessed_query_tokens,
            refined_query=refined_query,
            search_results=search_results,
            ranked_results=ranked_results,
            metrics=metrics,
            model=self.model,
        )

    def _build_run_results(
        self,
        sample_query: Optional[Query],
        ranked_results: list[SearchResult],
    ) -> RunResults:
        """Wrap ranked results in the run-results contract."""
        query_id = sample_query.query_id if sample_query else "sample_query"
        return {query_id: ranked_results}

    def _trace(self, message: str) -> None:
        print(message)

    def _trace_sample(self, label: str, value: Optional[Document | Query]) -> None:
        if value is None:
            self._trace(f"   {label}: unavailable")
            return
        identifier = value.doc_id if isinstance(value, Document) else value.query_id
        preview = value.text[:60].replace("\n", " ")
        self._trace(f"   {label}: {identifier} -> {preview!r}")

    def _trace_qrel(self, qrel: Optional[Qrels]) -> None:
        if not qrel:
            self._trace("   qrel: unavailable")
            return
        query_id = next(iter(qrel))
        doc_id = next(iter(qrel[query_id]))
        relevance = qrel[query_id][doc_id]
        self._trace(f"   qrel: query={query_id}, doc={doc_id}, rel={relevance}")


def create_default_pipeline(
    model: str = config.MODEL_NAMES["tfidf"],
    top_k: int = config.DEFAULT_TOP_K,
) -> SearchPipeline:
    """Build a STUB-MODE-ONLY pipeline for contract validation and quick demos.

    Uses StubRetriever and PlaceholderTextPreprocessor.  Do NOT call this
    factory from integrated or evaluation mode — use EngineRuntime instead,
    which builds real retrievers and registers them with SearchEngine.
    """
    from evaluation.evaluation_service import create_evaluation_service
    from preprocessing.preprocessing_manager import create_preprocessing_manager

    retriever = StubRetriever(model_name=model)
    search_engine = SearchEngine(retrievers={model: retriever})

    return SearchPipeline(
        preprocessor=create_preprocessing_manager("stub").lexical,
        query_refiner=create_query_refiner(),
        search_engine=search_engine,
        ranking_service=RankingService(ranker=ScoreRanker()),
        evaluator=create_evaluation_service(),
        model=model,
        top_k=top_k,
    )
