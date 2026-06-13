"""Synonym expansion service stub."""

from __future__ import annotations

from typing import Protocol, runtime_checkable


@runtime_checkable
class SynonymExpander(Protocol):
    """Contract for synonym expansion services."""

    def expand(self, query: str) -> str:
        """Return a query with synonyms expanded or appended."""
        ...


class BasicSynonymExpander:
    """Stub synonym expander. Implementation pending."""

    def expand(self, query: str) -> str:
        """Expand query terms with synonyms."""
        raise NotImplementedError("Synonym expansion is not implemented yet.")
