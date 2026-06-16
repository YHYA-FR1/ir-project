"""Backward-compatible re-exports for the evaluation package.

Prefer importing from evaluation submodules or evaluation.__init__ directly.
"""

from __future__ import annotations

from evaluation.base_evaluator import Evaluator
from evaluation.evaluation_service import EvaluationService
from evaluation.map import average_precision
from evaluation.ndcg import ndcg_at_k
from evaluation.precision import precision_at_k
from evaluation.recall import recall_at_k

# Legacy name kept for pipeline compatibility during migration.
MetricsEvaluator = EvaluationService
StubMetricsEvaluator = EvaluationService

__all__ = [
    "Evaluator",
    "EvaluationService",
    "MetricsEvaluator",
    "StubMetricsEvaluator",
    "average_precision",
    "ndcg_at_k",
    "precision_at_k",
    "recall_at_k",
]
