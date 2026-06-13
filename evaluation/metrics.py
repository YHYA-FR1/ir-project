"""Evaluation metrics and evaluator interface."""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from utils.schemas import Qrels, RunResults, SearchResult


@runtime_checkable
class Evaluator(Protocol):
    """Contract for evaluation services."""

    def evaluate(
        self,
        run_results: RunResults,
        qrels: Qrels,
        k: int = 10,
    ) -> dict[str, float]:
        """Evaluate retrieval results against relevance judgments."""
        ...


def precision_at_k(
    results: list[SearchResult],
    relevant_doc_ids: set[str],
    k: int = 10,
) -> float:
    """Compute Precision@k for a single query."""
    raise NotImplementedError("Precision@k is not implemented yet.")


def recall(
    results: list[SearchResult],
    relevant_doc_ids: set[str],
) -> float:
    """Compute Recall for a single query."""
    raise NotImplementedError("Recall is not implemented yet.")


def average_precision(
    results: list[SearchResult],
    relevant_doc_ids: set[str],
) -> float:
    """Compute Average Precision (AP) for a single query."""
    raise NotImplementedError("MAP is not implemented yet.")


def ndcg(
    results: list[SearchResult],
    relevant_doc_ids: set[str],
    k: int = 10,
) -> float:
    """Compute nDCG@k for a single query."""
    raise NotImplementedError("nDCG is not implemented yet.")


class MetricsEvaluator:
    """Stub evaluator that aggregates all required metrics."""

    def evaluate(
        self,
        run_results: RunResults,
        qrels: Qrels,
        k: int = 10,
    ) -> dict[str, float]:
        """Evaluate run results and return metric scores."""
        raise NotImplementedError("Evaluation pipeline is not implemented yet.")


class StubMetricsEvaluator:
    """Placeholder evaluator for pipeline sanity checks."""

    def evaluate(
        self,
        run_results: RunResults,
        qrels: Qrels,
        k: int = 10,
    ) -> dict[str, float]:
        """Return a typed default metrics dict without real computation."""
        return {
            "precision@10": 0.0,
            "recall": 0.0,
            "map": 0.0,
            "ndcg": 0.0,
        }
