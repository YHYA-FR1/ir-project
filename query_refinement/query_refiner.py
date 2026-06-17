"""Query refinement orchestration service."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import config
from query_refinement.base_refiner import (
    BaseQueryRefiner,
    QueryRefiner,
    RefinedQuery,
    RefinementStep,
    SpellCorrector,
    SynonymExpander,
)
from query_refinement.spell_corrector import (
    PassthroughSpellCorrector,
    RuleBasedSpellCorrector,
)
from query_refinement.synonym_expansion import (
    PassthroughSynonymExpander,
    StaticSynonymExpander,
    WordNetSynonymExpander,
)
from utils.schemas import Query


@dataclass
class RefinementConfig:
    """Configurable options for query refinement behavior."""

    enable_spell_correction: bool = True
    enable_synonym_expansion: bool = False
    enable_rewriting: bool = False
    max_expansions: int = 2
    lowercase: bool = True
    use_wordnet: bool = False


def _to_query(query: Query | str, query_id: str = "query") -> Query:
    if isinstance(query, Query):
        return query
    return Query(query_id=query_id, text=query)


class QueryRefinerService(BaseQueryRefiner):
    """Model-agnostic query refinement pipeline stage.

    Combines spell correction, synonym expansion, and optional rewriting
    through dependency injection. Each step is optional and fails safe.
    """

    def __init__(
        self,
        config: RefinementConfig | None = None,
        spell_corrector: SpellCorrector | None = None,
        synonym_expander: SynonymExpander | None = None,
    ) -> None:
        self.config = config or RefinementConfig()
        self.spell_corrector = spell_corrector or self._build_spell_corrector()
        self.synonym_expander = synonym_expander or self._build_synonym_expander()

    def refine(self, query: Query | str, **kwargs: Any) -> RefinedQuery:
        """Apply enabled refinement steps and return structured output."""
        query_id = kwargs.get("query_id", "query")
        original = _to_query(query, query_id=query_id)
        current_text = original.text
        steps: list[RefinementStep] = []

        if self.config.lowercase:
            lowered = current_text.lower()
            if lowered != current_text:
                steps.append(
                    RefinementStep(name="lowercase", before=current_text, after=lowered)
                )
                current_text = lowered

        if self.config.enable_spell_correction:
            corrected = self._safe_correct(current_text)
            if corrected != current_text:
                steps.append(
                    RefinementStep(
                        name="spell_correction",
                        before=current_text,
                        after=corrected,
                    )
                )
                current_text = corrected

        if self.config.enable_synonym_expansion:
            expanded = self._safe_expand(current_text)
            if expanded != current_text:
                steps.append(
                    RefinementStep(
                        name="synonym_expansion",
                        before=current_text,
                        after=expanded,
                    )
                )
                current_text = expanded

        if self.config.enable_rewriting:
            rewritten = self._rewrite(current_text)
            if rewritten != current_text:
                steps.append(
                    RefinementStep(name="rewrite", before=current_text, after=rewritten)
                )
                current_text = rewritten

        refined = Query(query_id=original.query_id, text=current_text)
        return RefinedQuery(original=original, query=refined, steps=steps)

    def refine_text(self, query_text: str, query_id: str = "query") -> str:
        """Convenience helper returning only the refined query text."""
        return self.refine(Query(query_id=query_id, text=query_text)).query.text

    def _safe_correct(self, text: str) -> str:
        try:
            return self.spell_corrector.correct(text)
        except Exception:
            return text

    def _safe_expand(self, text: str) -> str:
        try:
            return self.synonym_expander.expand(
                text,
                max_expansions=self.config.max_expansions,
            )
        except Exception:
            return text

    def _rewrite(self, text: str) -> str:
        """Minimal deterministic rewrite placeholder for future expansion."""
        normalized = " ".join(text.split())
        return normalized

    def _build_spell_corrector(self) -> SpellCorrector:
        if self.config.enable_spell_correction:
            return RuleBasedSpellCorrector()
        return PassthroughSpellCorrector()

    def _build_synonym_expander(self) -> SynonymExpander:
        if not self.config.enable_synonym_expansion:
            return PassthroughSynonymExpander()
        if self.config.use_wordnet:
            return WordNetSynonymExpander(fallback=StaticSynonymExpander())
        return StaticSynonymExpander()


def create_query_refiner(
    refinement_config: RefinementConfig | None = None,
) -> QueryRefinerService:
    """Factory using project defaults from config when available."""
    if refinement_config is None:
        defaults = getattr(config, "QUERY_REFINEMENT", {})
        refinement_config = RefinementConfig(
            enable_spell_correction=defaults.get("enable_spell_correction", True),
            enable_synonym_expansion=defaults.get("enable_synonym_expansion", False),
            enable_rewriting=defaults.get("enable_rewriting", False),
            max_expansions=defaults.get("max_expansions", 2),
            lowercase=defaults.get("lowercase", True),
            use_wordnet=defaults.get("use_wordnet", False),
        )
    return QueryRefinerService(config=refinement_config)


class PassthroughQueryRefiner:
    """Backward-compatible no-op refiner returning text unchanged."""

    def refine(self, query: str, rewrite: bool = False) -> str:
        return query

    def refine_query(self, query: Query | str) -> RefinedQuery:
        original = _to_query(query)
        return RefinedQuery(original=original, query=original, steps=[])
