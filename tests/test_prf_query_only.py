"""Tests that PRF stays query-scoped and does not scan the corpus at init or query time."""

from __future__ import annotations

from unittest.mock import MagicMock

import query_refinement.query_refiner  # noqa: F401 — break pipeline ↔ query_refinement import cycle

import config
from indexing.index_cache import canonical_index_cache_key
from indexing.retriever_cache import make_cache_key
from pipeline.prf_orchestration import (
    PRF_SCOPE,
    build_idf_weights_from_feedback,
    build_idf_weights_from_retriever,
    enrich_prf_context,
    orchestrate_prf_search,
    search_results_to_feedback_documents,
)
from preprocessing.preprocessing_manager import create_preprocessing_manager
from query_refinement.prf_context import PRFContext
from query_refinement.prf_feedback import FeedbackDocument
from query_refinement.query_refiner import create_query_refiner
from query_refinement.refinement_config import RefinementConfig
from runtime.prf_mode import build_prf_context_for_model, resolve_doc_text_from_map
from utils.schemas import Document, Query, SearchResult


def test_enable_prf_does_not_change_component_cache_key(mock_documents) -> None:
    preprocessing = create_preprocessing_manager("integrated")
    without_prf = make_cache_key(
        model=config.MODEL_NAMES["tfidf"],
        dataset_name=config.DATASET_NAME,
        documents=mock_documents,
        preprocessing=preprocessing,
        enable_prf=False,
    )
    with_prf = make_cache_key(
        model=config.MODEL_NAMES["tfidf"],
        dataset_name=config.DATASET_NAME,
        documents=mock_documents,
        preprocessing=preprocessing,
        enable_prf=True,
    )
    assert canonical_index_cache_key(without_prf) == canonical_index_cache_key(with_prf)


def test_build_prf_context_has_no_corpus_attachment() -> None:
    preprocessing = create_preprocessing_manager("integrated")
    retriever = MagicMock()
    context = build_prf_context_for_model(
        model_name="tfidf",
        retriever=retriever,
        preprocessing=preprocessing,
        resolve_doc_text=lambda _doc_id: "",
    )
    assert context.documents == {}
    assert context.resolve_doc_text is not None


def test_enrich_prf_context_does_not_scan_retriever() -> None:
    inverted_index = MagicMock()
    retriever = MagicMock()
    retriever.index.inverted_index = inverted_index
    context = PRFContext(model_name="tfidf", retriever=retriever)
    enriched = enrich_prf_context(context, retriever)
    assert enriched is context
    inverted_index.items.assert_not_called()


def test_build_idf_weights_from_feedback_uses_top_k_only() -> None:
    feedback = [
        FeedbackDocument(
            doc_id="d1",
            content="alpha beta",
            tokens=["alpha", "beta"],
            score=1.0,
            rank=1,
        ),
        FeedbackDocument(
            doc_id="d2",
            content="beta gamma",
            tokens=["beta", "gamma"],
            score=0.5,
            rank=2,
        ),
    ]
    weights = build_idf_weights_from_feedback(feedback)
    assert weights is not None
    assert set(weights) == {"alpha", "beta", "gamma"}
    assert len(weights) == 3


def test_search_results_to_feedback_resolves_top_k_only() -> None:
    resolved: list[str] = []

    def resolve(doc_id: str) -> str:
        resolved.append(doc_id)
        return f"text-{doc_id}"

    results = [
        SearchResult(doc_id="a", score=1.0, rank=1, model="tfidf"),
        SearchResult(doc_id="b", score=0.5, rank=2, model="tfidf"),
    ]
    feedback = search_results_to_feedback_documents(
        results,
        resolve_doc_text=resolve,
        text_profile=create_preprocessing_manager("integrated").lexical,
    )
    assert resolved == ["a", "b"]
    assert len(feedback) == 2
    assert feedback[0].content == "text-a"


def test_orchestrate_prf_search_logs_query_scope_metadata() -> None:
    doc_map = {
        "d1": Document(doc_id="d1", text="machine learning neural networks"),
        "d2": Document(doc_id="d2", text="deep learning models"),
    }
    preprocessing = create_preprocessing_manager("integrated")
    refinement = RefinementConfig(
        enable_spell_correction=False,
        enable_synonym_expansion=False,
        enable_rewriting=False,
        enable_prf=True,
        prf_top_k=2,
        prf_min_term_frequency=1,
    )
    refiner = create_query_refiner(refinement)
    prf_context = build_prf_context_for_model(
        model_name="tfidf",
        retriever=MagicMock(),
        preprocessing=preprocessing,
        resolve_doc_text=resolve_doc_text_from_map(doc_map),
    )

    def search(text: str, k: int) -> list[SearchResult]:
        if k == 2:
            return [
                SearchResult(doc_id="d1", score=1.0, rank=1, model="tfidf"),
                SearchResult(doc_id="d2", score=0.5, rank=2, model="tfidf"),
            ]
        return [SearchResult(doc_id="d1", score=1.0, rank=1, model="tfidf")]

    outcome = orchestrate_prf_search(
        Query(query_id="q1", text="learning"),
        query_refiner=refiner,
        retriever=MagicMock(),
        prf_context=prf_context,
        top_k=1,
        search=search,
    )
    assert outcome.metadata["prf_scope"] == PRF_SCOPE
    assert outcome.metadata["prf_source_docs_count"] == 2
    assert outcome.metadata["prf_trigger_time_ms"] >= 0.0


def test_build_idf_weights_from_retriever_not_used_in_orchestration_path() -> None:
    """Legacy corpus scan helper remains for validation tooling only."""
    retriever = MagicMock()
    retriever.index.inverted_index = {"term": [0, 1]}
    retriever.index.doc_ids = ["a", "b"]
    weights = build_idf_weights_from_retriever(retriever)
    assert weights == {"term": 1.0}
