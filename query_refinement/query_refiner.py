"""Query refiner that combines spell correction, expansion, and rewriting."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

from query_refinement.spell_corrector import BasicSpellCorrector, SpellCorrector
from query_refinement.synonym_expansion import BasicSynonymExpander, SynonymExpander


@dataclass
class QueryRefiner:
    """Orchestrates query refinement steps before retrieval.

    Combines spell correction, synonym expansion, optional query history
    weighting, and optional query rewriting. Each step is injectable so
    components can be tested and replaced independently.
    """

    spell_corrector: SpellCorrector = field(default_factory=BasicSpellCorrector)
    synonym_expander: SynonymExpander = field(default_factory=BasicSynonymExpander)
    query_history: Optional[list[str]] = None

    def refine(self, query: str, rewrite: bool = False) -> str:
        """Apply configured refinement steps to a raw query."""
        raise NotImplementedError("Query refinement is not implemented yet.")

    def apply_history_weighting(self, query: str) -> str:
        """Optionally boost terms based on prior query history."""
        raise NotImplementedError("Query history weighting is not implemented yet.")

    def rewrite(self, query: str) -> str:
        """Optionally rewrite the query for improved retrieval."""
        raise NotImplementedError("Query rewriting is not implemented yet.")


class PassthroughQueryRefiner:
    """Minimal placeholder refiner that returns the query unchanged."""

    def refine(self, query: str, rewrite: bool = False) -> str:
        """Return the query without modification."""
        return query
