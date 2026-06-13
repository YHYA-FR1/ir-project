"""Spell correction service stub."""

from __future__ import annotations

from typing import Protocol, runtime_checkable


@runtime_checkable
class SpellCorrector(Protocol):
    """Contract for spell correction services."""

    def correct(self, query: str) -> str:
        """Return a spell-corrected version of the query."""
        ...


class BasicSpellCorrector:
    """Stub spell corrector. Implementation pending."""

    def correct(self, query: str) -> str:
        """Correct spelling errors in the query."""
        raise NotImplementedError("Spell correction is not implemented yet.")
