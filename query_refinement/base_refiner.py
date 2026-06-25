"""Backward-compatible re-exports of query refinement contracts.

Prefer importing from ``query_refinement.base`` for new code.
"""

from query_refinement.base import (
    BaseQueryExpander,
    BaseQueryRefiner,
    ExpandedQuery,
    QueryExpander,
    QueryRefiner,
    RefinedQuery,
    RefinementStep,
    SpellCorrector,
    SynonymExpander,
)

__all__ = [
    "BaseQueryExpander",
    "BaseQueryRefiner",
    "ExpandedQuery",
    "QueryExpander",
    "QueryRefiner",
    "RefinedQuery",
    "RefinementStep",
    "SpellCorrector",
    "SynonymExpander",
]
