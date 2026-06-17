"""Frozen contracts for query refinement."""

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
class RefinedQuery:
    """Result of query refinement with preserved original and change metadata."""

    original: Query
    query: Query
    steps: list[RefinementStep] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    @property
    def changed(self) -> bool:
        """Return True when refined text differs from the original."""
        return self.original.text != self.query.text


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

    def refine(self, query: Query | str, **kwargs: Any) -> RefinedQuery:
        """Refine a query and return structured refinement output."""
        ...


class BaseQueryRefiner(ABC):
    """Abstract base class enforcing the query refiner contract."""

    @abstractmethod
    def refine(self, query: Query | str, **kwargs: Any) -> RefinedQuery:
        """Refine a query and return structured refinement output."""
        raise NotImplementedError
