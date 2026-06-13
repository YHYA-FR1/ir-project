"""Shared data contracts for the IR system.

FROZEN DAY-1 CONTRACTS — do not redefine these types elsewhere.
Import Document, Query, and SearchResult from this module only.
"""

from __future__ import annotations

from dataclasses import dataclass

Tokens = list[str]
Qrels = dict[str, dict[str, int]]
RunResults = dict[str, list["SearchResult"]]


@dataclass
class Document:
    """A document in the corpus."""

    doc_id: str
    text: str
    title: str | None = None


@dataclass
class Query:
    """A search query."""

    query_id: str
    text: str


@dataclass
class SearchResult:
    """A single ranked retrieval result."""

    doc_id: str
    score: float
    rank: int
    model: str
