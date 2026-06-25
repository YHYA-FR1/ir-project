"""Backward-compatible query refinement entry points.

New code should prefer ``query_refinement.service.QueryRefinementService``.
"""

from __future__ import annotations

from query_refinement.base import ExpandedQuery, RefinedQuery
from query_refinement.refinement_config import RefinementConfig, RuleBasedConfig
from query_refinement.service import (
    QueryRefinementService,
    create_query_refinement_service,
)
from utils.schemas import Query


QueryRefinerService = QueryRefinementService


def _to_query(query: Query | str, query_id: str = "query") -> Query:
    if isinstance(query, Query):
        return query
    return Query(query_id=query_id, text=query)


def create_query_refiner(
    refinement_config: RefinementConfig | None = None,
) -> QueryRefinerService:
    """Factory using project defaults from config when available."""
    return create_query_refinement_service(refinement_config)


class PassthroughQueryRefiner:
    """Backward-compatible no-op refiner returning text unchanged."""

    def refine(self, query: str, rewrite: bool = False) -> str:
        return query

    def refine_query(self, query: Query | str) -> RefinedQuery:
        original = _to_query(query)
        return RefinedQuery(original=original, query=original, steps=[], notes=[])
