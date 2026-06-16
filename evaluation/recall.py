"""Recall@K metric."""

from __future__ import annotations

from evaluation.base_evaluator import relevant_doc_ids
from utils.schemas import SearchResult


def recall_at_k(
    results: list[SearchResult],
    qrels_for_query: dict[str, int],
    k: int = 10,
) -> float:
    """Compute Recall@K for a single query."""
    if k <= 0:
        return 0.0

    relevant = relevant_doc_ids(qrels_for_query)
    if not relevant:
        return 0.0

    top_k = results[:k]
    hits = sum(1 for result in top_k if result.doc_id in relevant)
    return hits / len(relevant)
