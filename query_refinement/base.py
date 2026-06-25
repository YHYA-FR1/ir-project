"""Unified contracts for query expansion and refinement strategies."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

from utils.schemas import Query


@dataclass
class RefinementStep:
    """Metadata describing a single refinement transformation."""

    name: str
    before: str
    after: str


@dataclass
class ExpandedQuery:
    """Structured result of query expansion or refinement."""

    original: Query
    query: Query
    steps: list[RefinementStep] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def changed(self) -> bool:
        """Return True when refined text differs from the original."""
        return self.original.text != self.query.text


# Backward-compatible alias used across the project.
RefinedQuery = ExpandedQuery


@runtime_checkable
class QueryExpander(Protocol):
    """Contract for query expansion / refinement strategies.

    Implementations must be deterministic and must not depend on retrieval
    results or corpus statistics unless optional context is explicitly used.
    """

    def expand(self, query: Query, context: Any | None = None) -> ExpandedQuery:
        """Expand or refine a query and return structured output."""
        ...


@runtime_checkable
class SpellCorrector(Protocol):
    """Contract for spell correction services."""

    def correct(self, text: str) -> str:
        """Return a spell-corrected version of the query text."""
        ...


@runtime_checkable
class SynonymExpander(Protocol):
    """Contract for synonym expansion services."""

    def expand(self, text: str, max_expansions: int = 2) -> str:
        """Return query text with optional synonym terms appended."""
        ...


@runtime_checkable
class QueryRefiner(Protocol):
    """Contract for end-to-end query refinement services."""

    def refine(self, query: Query | str, **kwargs: Any) -> ExpandedQuery:
        """Refine a query and return structured refinement output."""
        ...


class BaseQueryExpander(ABC):
    """Abstract base class enforcing the query expander contract."""

    @abstractmethod
    def expand(self, query: Query, context: Any | None = None) -> ExpandedQuery:
        """Expand or refine a query and return structured output."""
        raise NotImplementedError


class BaseQueryRefiner(ABC):
    """Abstract base class enforcing the query refiner contract."""

    @abstractmethod
    def refine(self, query: Query | str, **kwargs: Any) -> ExpandedQuery:
        """Refine a query and return structured refinement output."""
        raise NotImplementedError
