"""Tests for official evaluation integrity and leakage prevention."""

from __future__ import annotations

import pytest

import config
from evaluation.evaluation_service import EvaluationService
from evaluation.integrity import (
    EvaluationIntegrityError,
    is_synthetic_query_id,
    prepare_official_evaluation,
    run_official_evaluation,
)
from evaluation.report import RuntimeEvaluationArtifact
from utils.schemas import Qrels, Query, SearchResult


def _official_ids() -> set[str]:
    return {"q1", "q2", "q3"}


def _queries() -> list[Query]:
    return [
        Query(query_id="q1", text="alpha"),
        Query(query_id="q2", text="beta"),
    ]


def _qrels() -> Qrels:
    return {"q1": {"d1": 1}, "q2": {"d2": 1}}


def _run_results() -> dict[str, list[SearchResult]]:
    return {
        "q1": [SearchResult(doc_id="d1", score=1.0, rank=1, model="tfidf")],
        "q2": [SearchResult(doc_id="d2", score=0.5, rank=1, model="tfidf")],
    }


def test_prepare_official_evaluation_aligns_qrels_and_run_results() -> None:
    bundle = prepare_official_evaluation(
        dataset_name=config.DATASET_NAME,
        queries=_queries(),
        qrels=_qrels(),
        run_results=_run_results(),
        documents_count=100,
        official_query_ids=_official_ids(),
    )
    assert set(bundle.run_results.keys()) == {"q1", "q2"}
    assert set(bundle.qrels.keys()) == {"q1", "q2"}
    assert bundle.report.official_test_only is True
    assert bundle.report.evaluation_split == "test"
    assert bundle.report.qrel_judgment_count == 2


def test_rejects_synthetic_query_ids_in_run_results() -> None:
    run_results = {
        "web_query": [SearchResult(doc_id="d1", score=1.0, rank=1, model="tfidf")],
    }
    with pytest.raises(EvaluationIntegrityError, match="Synthetic"):
        prepare_official_evaluation(
            dataset_name=config.DATASET_NAME,
            queries=[Query(query_id="web_query", text="adhoc")],
            qrels={"web_query": {"d1": 1}},
            run_results=run_results,
            documents_count=1,
            official_query_ids=_official_ids() | {"web_query"},
        )


def test_rejects_non_official_query_ids() -> None:
    with pytest.raises(EvaluationIntegrityError, match="official"):
        prepare_official_evaluation(
            dataset_name=config.DATASET_NAME,
            queries=[Query(query_id="generated_99", text="fake")],
            qrels={},
            run_results={},
            documents_count=1,
            official_query_ids=_official_ids(),
        )


def test_excludes_queries_without_qrels_from_metrics() -> None:
    run_results = _run_results()
    run_results["q3"] = [
        SearchResult(doc_id="d3", score=0.1, rank=1, model="tfidf"),
    ]
    bundle = prepare_official_evaluation(
        dataset_name=config.DATASET_NAME,
        queries=[
            *_queries(),
            Query(query_id="q3", text="gamma"),
        ],
        qrels=_qrels(),
        run_results=run_results,
        documents_count=100,
        official_query_ids=_official_ids(),
    )
    assert bundle.report.excluded_without_qrels == ("q3",)
    assert "q3" not in bundle.run_results


def test_evaluation_service_uses_intersection_only() -> None:
    service = EvaluationService()
    metrics = service.evaluate(
        {"q1": _run_results()["q1"]},
        {"q1": {"d1": 1}, "q_only_in_qrels": {"d9": 1}},
        k=1,
    )
    assert metrics["precision_at_k"] == 1.0


def test_run_official_evaluation_end_to_end() -> None:
    metrics, report = run_official_evaluation(
        EvaluationService(),
        dataset_name=config.DATASET_NAME,
        queries=_queries(),
        qrels=_qrels(),
        run_results=_run_results(),
        documents_count=50,
        k=1,
        official_query_ids=_official_ids(),
    )
    assert report.queries_with_qrels == 2
    assert metrics["precision_at_k"] > 0.0


def test_runtime_artifact_includes_evaluation_provenance() -> None:
    artifact = RuntimeEvaluationArtifact.from_runtime_run(
        mode="evaluation",
        dataset_name=config.DATASET_NAME,
        model="bm25",
        doc_limit=1000,
        query_limit=20,
        top_k=10,
        documents_indexed=1000,
        queries_evaluated=20,
        queries_with_qrels=18,
        failed_queries=0,
        metrics={
            "precision_at_k": 0.1,
            "recall_at_k": 0.2,
            "map_at_k": 0.3,
            "ndcg_at_k": 0.4,
        },
        evaluation_provenance={
            "official_test_only": True,
            "evaluation_split": "test",
            "qrel_judgment_count": 5000,
        },
    )
    markdown = artifact.to_markdown()
    assert "official_test_only" in markdown
    assert "evaluation_split" in markdown


def test_is_synthetic_query_id_detects_internal_prefixes() -> None:
    assert is_synthetic_query_id("web_query")
    assert is_synthetic_query_id("internal_batch")
    assert not is_synthetic_query_id("test-query-1")
