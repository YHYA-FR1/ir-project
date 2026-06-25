"""Evaluation metrics and pipelines."""

from evaluation.base_evaluator import BaseEvaluator, Evaluator, relevant_doc_ids
from evaluation.evaluation_service import EvaluationService, create_evaluation_service
from evaluation.map import average_precision
from evaluation.ndcg import ndcg_at_k
from evaluation.precision import precision_at_k
from evaluation.recall import recall_at_k
from evaluation.report import EvaluationReport, QueryMetrics, RuntimeEvaluationArtifact

__all__ = [
    "BaseEvaluator",
    "EvaluationReport",
    "EvaluationService",
    "Evaluator",
    "QueryMetrics",
    "RuntimeEvaluationArtifact",
    "average_precision",
    "create_evaluation_service",
    "ndcg_at_k",
    "precision_at_k",
    "recall_at_k",
    "relevant_doc_ids",
]
