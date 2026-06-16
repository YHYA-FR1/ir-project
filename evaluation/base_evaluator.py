"""Frozen evaluator interface for the evaluation service layer.

FROZEN CONTRACT — every evaluator must implement:

    evaluate(run_results, qrels, k=10) -> dict[str, float]
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Protocol, runtime_checkable

from utils.schemas import Qrels, RunResults


def relevant_doc_ids(qrels_for_query: dict[str, int]) -> set[str]:
    """Return document IDs with positive relevance."""
    return {doc_id for doc_id, relevance in qrels_for_query.items() if relevance > 0}


@runtime_checkable
class Evaluator(Protocol):
    """Structural contract for evaluation services."""

    def evaluate(
        self,
        run_results: RunResults,
        qrels: Qrels,
        k: int = 10,
    ) -> dict[str, float]:
        """Evaluate ranked retrieval results against relevance judgments."""
        ...


class BaseEvaluator(ABC):
    """Abstract base class that enforces the frozen evaluator contract."""

    @abstractmethod
    def evaluate(
        self,
        run_results: RunResults,
        qrels: Qrels,
        k: int = 10,
    ) -> dict[str, float]:
        """Evaluate run results and return aggregated metric scores."""
        raise NotImplementedError
