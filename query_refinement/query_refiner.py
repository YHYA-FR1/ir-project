"""Level-2 query refinement orchestration service."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Literal

import config
from query_refinement.base_refiner import (
    BaseQueryRefiner,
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
    Level2SynonymExpander,
    PassthroughSynonymExpander,
    SynonymSource,
)
from utils.schemas import Query

SynonymSourceConfig = Literal["static", "wordnet", "both"]


@dataclass
class RefinementConfig:
    """Configurable options for Level-1/2 query refinement."""

    enable_spell_correction: bool = True
    enable_synonym_expansion: bool = False
    synonym_source: SynonymSourceConfig = "static"
    enable_rewriting: bool = True
    max_expansions: int = 2
    lowercase: bool = True


def _to_query(query: Query | str, query_id: str = "query") -> Query:
    if isinstance(query, Query):
        return query
    return Query(query_id=query_id, text=query)


def _normalize_whitespace(text: str) -> str:
    """Collapse repeated whitespace while preserving single spaces."""
    return re.sub(r"\s+", " ", text).strip()


class QueryRefinerService(BaseQueryRefiner):
    """Deterministic query refiner: normalize, correct, expand, rewrite.

    Level 1: rule-based spell correction and optional rewriting.
    Level 2: static and/or WordNet synonym expansion via configuration.
    Each step is optional, injectable, and fails safe.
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
        original = _to_query(query, query_id=kwargs.get("query_id", "query"))
        notes: list[str] = []

        if not original.text.strip():
            notes.append("empty query: returned unchanged")
            return RefinedQuery(original=original, query=original, steps=[], notes=notes)

        current_text = original.text
        steps: list[RefinementStep] = []

        normalized = _normalize_whitespace(current_text)
        if normalized != current_text:
            steps.append(
                RefinementStep(name="normalize", before=current_text, after=normalized)
            )
            current_text = normalized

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
                step_name = f"synonym_expansion_{self.config.synonym_source}"
                steps.append(
                    RefinementStep(
                        name=step_name,
                        before=current_text,
                        after=expanded,
                    )
                )
                current_text = expanded
                expansion_mode = getattr(self.synonym_expander, "last_mode", "unknown")
                notes.append(
                    f"synonym expansion ({self.config.synonym_source}) mode={expansion_mode}"
                )

        if self.config.enable_rewriting:
            rewritten = self._rewrite(current_text)
            if rewritten != current_text:
                steps.append(
                    RefinementStep(name="rewrite", before=current_text, after=rewritten)
                )
                current_text = rewritten

        refined = Query(query_id=original.query_id, text=current_text)
        if not steps:
            notes.append("no changes applied")

        return RefinedQuery(
            original=original,
            query=refined,
            steps=steps,
            notes=notes,
        )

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
        """Lightweight rewrite: collapse whitespace and preserve token order."""
        return _normalize_whitespace(text)

    def _build_spell_corrector(self) -> SpellCorrector:
        if self.config.enable_spell_correction:
            return RuleBasedSpellCorrector()
        return PassthroughSpellCorrector()

    def _build_synonym_expander(self) -> SynonymExpander:
        if self.config.enable_synonym_expansion:
            source: SynonymSource = self.config.synonym_source
            return Level2SynonymExpander(source=source)
        return PassthroughSynonymExpander()


def create_query_refiner(
    refinement_config: RefinementConfig | None = None,
) -> QueryRefinerService:
    """Factory using project defaults from config when available."""
    if refinement_config is None:
        defaults = getattr(config, "QUERY_REFINEMENT", {})
        refinement_config = RefinementConfig(
            enable_spell_correction=defaults.get("enable_spell_correction", True),
            enable_synonym_expansion=defaults.get("enable_synonym_expansion", False),
            synonym_source=defaults.get("synonym_source", "static"),
            enable_rewriting=defaults.get("enable_rewriting", True),
            max_expansions=defaults.get("max_expansions", 2),
            lowercase=defaults.get("lowercase", True),
        )
    return QueryRefinerService(config=refinement_config)


class PassthroughQueryRefiner:
    """Backward-compatible no-op refiner returning text unchanged."""

    def refine(self, query: str, rewrite: bool = False) -> str:
        return query

    def refine_query(self, query: Query | str) -> RefinedQuery:
        original = _to_query(query)
        return RefinedQuery(original=original, query=original, steps=[], notes=[])
