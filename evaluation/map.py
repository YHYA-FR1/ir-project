"""Mean Average Precision (MAP) metric."""

from __future__ import annotations

from evaluation.base_evaluator import relevant_doc_ids
from utils.schemas import SearchResult


def average_precision(
    results: list[SearchResult],
    qrels_for_query: dict[str, int],
) -> float:
    """Compute Average Precision for a single query."""
    relevant = relevant_doc_ids(qrels_for_query)
    if not relevant:
        return 0.0

    hits = 0
    sum_precisions = 0.0
    for index, result in enumerate(results, start=1):
        if result.doc_id in relevant:
            hits += 1
            sum_precisions += hits / index

    return sum_precisions / len(relevant)
