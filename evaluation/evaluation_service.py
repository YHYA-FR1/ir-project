"""Evaluation orchestration service — single entry point for metrics."""

from __future__ import annotations

from typing import Any

from evaluation.base_evaluator import BaseEvaluator, Evaluator
from evaluation.map import average_precision
from evaluation.ndcg import ndcg_at_k
from evaluation.precision import precision_at_k
from evaluation.recall import recall_at_k
from evaluation.report import EvaluationReport, QueryMetrics
from utils.schemas import Qrels, RunResults


class EvaluationService(BaseEvaluator):
    """Computes standard IR metrics from ranked results and qrels.

    Model-agnostic and independent from retrieval, ranking, and UI layers.
    """

    def evaluate(
        self,
        run_results: RunResults,
        qrels: Qrels,
        k: int = 10,
    ) -> dict[str, float]:
        """Compute aggregated metrics across all evaluated queries."""
        return self.evaluate_detailed(run_results, qrels, k=k).aggregated

    def evaluate_detailed(
        self,
        run_results: RunResults,
        qrels: Qrels,
        k: int = 10,
        run_metadata: dict[str, str] | None = None,
    ) -> EvaluationReport:
        """Compute per-query and aggregated metrics.

        Only queries present in both *run_results* and *qrels* are scored.
        Callers should pass outputs from ``prepare_official_evaluation`` so
        metrics are computed on official judged queries only.
        """
        query_ids = sorted(set(run_results.keys()) & set(qrels.keys()))
        per_query: dict[str, QueryMetrics] = {}

        for query_id in query_ids:
            results = run_results.get(query_id, [])
            qrels_for_query = qrels.get(query_id, {})
            per_query[query_id] = QueryMetrics(
                query_id=query_id,
                precision_at_k=precision_at_k(results, qrels_for_query, k=k),
                recall_at_k=recall_at_k(results, qrels_for_query, k=k),
                map_score=average_precision(results, qrels_for_query),
                ndcg_at_k=ndcg_at_k(results, qrels_for_query, k=k),
            )

        aggregated = self._aggregate(per_query)
        return EvaluationReport(
            per_query=per_query,
            aggregated=aggregated,
            k=k,
            run_metadata=run_metadata or {},
        )

    def _aggregate(self, per_query: dict[str, QueryMetrics]) -> dict[str, float]:
        """Average per-query metrics into a single summary dict."""
        if not per_query:
            return {
                "precision_at_k": 0.0,
                "recall_at_k": 0.0,
                "map_at_k": 0.0,
                "ndcg_at_k": 0.0,
            }

        count = len(per_query)
        return {
            "precision_at_k": sum(m.precision_at_k for m in per_query.values()) / count,
            "recall_at_k": sum(m.recall_at_k for m in per_query.values()) / count,
            "map_at_k": sum(m.map_score for m in per_query.values()) / count,
            "ndcg_at_k": sum(m.ndcg_at_k for m in per_query.values()) / count,
        }


def create_evaluation_service() -> EvaluationService:
    """Factory for the default evaluation service."""
    return EvaluationService()
