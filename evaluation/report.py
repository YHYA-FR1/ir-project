"""Typed structures for evaluation reporting."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class QueryMetrics:
    """Per-query metric scores."""

    query_id: str
    precision_at_k: float
    recall_at_k: float
    map_score: float
    ndcg_at_k: float


@dataclass
class EvaluationReport:
    """Aggregated evaluation output for a retrieval run."""

    per_query: dict[str, QueryMetrics] = field(default_factory=dict)
    aggregated: dict[str, float] = field(default_factory=dict)
    k: int = 10
    run_metadata: dict[str, str] = field(default_factory=dict)
