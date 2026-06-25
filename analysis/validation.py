"""Validation for query error analysis (deterministic, no dataset download)."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from analysis.config import ErrorAnalysisConfig
from analysis.diagnostics_report import ErrorAnalysisReport
from analysis.error_analysis import (
    QueryConditionDiagnostic,
    attach_baseline_deltas,
    build_per_query_cluster_input,
    summarize_best_conditions,
    summarize_condition_deltas,
)
from analysis.failure_clusters import assign_failure_clusters, build_cluster_index
from analysis.query_taxonomy import classify_query_profile
from analysis.runner import ErrorAnalysisRunner
from preprocessing.preprocessing_manager import create_preprocessing_manager
from retrieval.bm25_retriever import BM25Retriever
from retrieval.embedding_retriever import EmbeddingRetriever
from utils.schemas import Document, Query


def _tiny_corpus() -> tuple[list[Document], list[Query], dict[str, dict[str, int]]]:
    documents = [
        Document("d1", "information retrieval vector space model ranking"),
        Document("d2", "query expansion pseudo relevance feedback retrieval"),
        Document("d3", "bm25 probabilistic ranking lexical retrieval"),
        Document("d4", "semantic embedding nearest neighbor expansion"),
    ]
    queries = [
        Query("q1", "retrieval ranking feedback"),
        Query("q2", "what is query expansion embedding"),
    ]
    qrels = {
        "q1": {"d1": 1, "d2": 1},
        "q2": {"d2": 1, "d4": 1},
    }
    return documents, queries, qrels


class _TinyEncoder:
    def __call__(self, texts: list[str]) -> np.ndarray:
        rows = []
        for text in texts:
            seed = sum(ord(c) for c in text) % 997
            rows.append(
                np.array([(seed * (i + 1)) % 101 / 101.0 for i in range(8)], dtype=float)
            )
        return np.stack(rows)


def validate_query_taxonomy() -> None:
    tags = classify_query_profile("what how why")
    if "short_query" not in tags:
        raise ValueError("Short query must be classified as short_query")
    if "ambiguous_query" not in tags:
        raise ValueError("Ambiguous short query must include ambiguous_query")


def validate_failure_cluster_determinism() -> None:
    by_condition = {
        "baseline": {
            "original_query": "test query",
            "refined_query": "test query",
            "map_score": 0.2,
            "recall_at_k": 0.1,
            "qrel_overlap": 0,
            "relevant_count": 2,
        },
        "rule_wordnet_embedding": {
            "original_query": "test query",
            "refined_query": "test query extra terms added here",
            "map_score": 0.1,
            "recall_at_k": 0.3,
        },
    }
    first = assign_failure_clusters(
        model="bm25", query_id="q1", by_condition=by_condition
    )
    second = assign_failure_clusters(
        model="bm25", query_id="q1", by_condition=by_condition
    )
    if first != second:
        raise ValueError("Failure cluster assignment must be deterministic")


def validate_baseline_deltas() -> None:
    records = [
        QueryConditionDiagnostic(
            query_id="q1",
            original_query="a",
            refined_query="a",
            model="bm25",
            condition="baseline",
            retrieved_doc_ids=["d1"],
            relevant_doc_ids=["d1"],
            qrel_overlap=1,
            relevant_count=1,
            precision_at_k=1.0,
            recall_at_k=1.0,
            map_score=1.0,
            ndcg_at_k=1.0,
        ),
        QueryConditionDiagnostic(
            query_id="q1",
            original_query="a",
            refined_query="a b",
            model="bm25",
            condition="rule_based",
            retrieved_doc_ids=["d1"],
            relevant_doc_ids=["d1"],
            qrel_overlap=1,
            relevant_count=1,
            precision_at_k=0.5,
            recall_at_k=1.0,
            map_score=0.5,
            ndcg_at_k=0.7,
        ),
    ]
    attach_baseline_deltas(records)
    rule = records[1]
    if not math.isclose(rule.delta_map, -0.5):
        raise ValueError(f"Expected delta_map=-0.5, got {rule.delta_map}")
    if not rule.failure_reasons:
        raise ValueError("Degraded query must include failure reasons")


def validate_tiny_error_analysis_run() -> None:
    documents, queries, qrels = _tiny_corpus()

    class _TinyRunnerWithRetriever(ErrorAnalysisRunner):
        def _load_corpus(self) -> tuple[list[Document], list[Query], Any]:
            return documents, queries, qrels

    cfg = ErrorAnalysisConfig(
        dataset_name="tiny/local",
        doc_limit=len(documents),
        query_limit=len(queries),
        top_k=3,
        models=["bm25"],
        verbose=False,
    )

    import analysis.runner as runner_module

    original_build = runner_module.build_retriever

    def patched_build(model: str, docs: list[Document], prep: Any) -> Any:
        preprocessing = create_preprocessing_manager("evaluation")
        if model == "bm25":
            return BM25Retriever(docs, text_profile=preprocessing.lexical)
        if model == "embedding":
            return EmbeddingRetriever(
                docs, encoder=_TinyEncoder(), text_profile=preprocessing.embedding
            )
        return original_build(model, docs, prep)

    runner_module.build_retriever = patched_build
    try:
        report = _TinyRunnerWithRetriever(cfg).run()
    finally:
        runner_module.build_retriever = original_build

    if not report.records:
        raise ValueError("Tiny error analysis must produce records")
    if not report.artifact_paths:
        raise ValueError("Tiny error analysis must export artifacts")
    if not report.condition_summaries:
        raise ValueError("Tiny error analysis must summarize condition deltas")

    expected_per_model = len(queries) * len(cfg.conditions)
    bm25_records = [r for r in report.records if r.model == "bm25"]
    if len(bm25_records) != expected_per_model:
        raise ValueError(
            f"Expected {expected_per_model} bm25 records, got {len(bm25_records)}"
        )

    summaries = summarize_best_conditions(report.records)
    if len(summaries) != len(queries):
        raise ValueError("Best-condition summary must cover all queries")

    assignments = build_per_query_cluster_input(report.records)
    clusters = build_cluster_index(assignments)
    if not isinstance(clusters, list):
        raise ValueError("Cluster index must return a list")


def validate_error_analysis() -> None:
    validate_query_taxonomy()
    validate_failure_cluster_determinism()
    validate_baseline_deltas()
    validate_tiny_error_analysis_run()


if __name__ == "__main__":
    validate_error_analysis()
    print("Error analysis validation: PASS")
