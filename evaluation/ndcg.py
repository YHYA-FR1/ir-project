"""nDCG@K metric with support for graded relevance."""

from __future__ import annotations

import math

from utils.schemas import SearchResult


def _dcg(relevances: list[int]) -> float:
    """Compute discounted cumulative gain for a relevance list."""
    return sum(
        (2**relevance - 1) / math.log2(index + 2)
        for index, relevance in enumerate(relevances)
    )


def ndcg_at_k(
    results: list[SearchResult],
    qrels_for_query: dict[str, int],
    k: int = 10,
) -> float:
    """Compute nDCG@K for a single query.

    Supports graded relevance when qrels contain values greater than 1.
    Binary relevance (0/1) is handled as a special case.
    """
    if k <= 0:
        return 0.0

    actual_relevances = [qrels_for_query.get(result.doc_id, 0) for result in results[:k]]
    ideal_relevances = sorted(qrels_for_query.values(), reverse=True)[:k]

    ideal_dcg = _dcg(ideal_relevances)
    if ideal_dcg == 0.0:
        return 0.0

    return _dcg(actual_relevances) / ideal_dcg
