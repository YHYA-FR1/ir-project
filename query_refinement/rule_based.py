"""Phase 1 deterministic rule-based query expansion pipeline."""

from __future__ import annotations

from typing import Any

from query_refinement.base import (
    BaseQueryExpander,
    ExpandedQuery,
    RefinementStep,
    SpellCorrector,
    SynonymExpander,
)
from query_refinement.normalization import apply_normalization, normalize_whitespace
from query_refinement.refinement_config import RefinementConfig
from query_refinement.spell_corrector import (
    PassthroughSpellCorrector,
    RuleBasedSpellCorrector,
)
from query_refinement.synonym_expansion import (
    PassthroughSynonymExpander,
    StaticSynonymExpander,
)
from utils.schemas import Query


class RuleBasedQueryExpander(BaseQueryExpander):
    """Deterministic Phase 1 expander: normalize, correct, static expand, rewrite.

    WordNet expansion is handled separately by ``WordNetQueryExpander`` (Phase 2).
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

    def expand(self, query: Query, context: Any | None = None) -> ExpandedQuery:
        """Apply the Phase 1 pipeline in fixed order and return structured output."""
        _ = context
        notes: list[str] = []

        if not query.text.strip():
            notes.append("empty query: returned unchanged")
            return ExpandedQuery(original=query, query=query, steps=[], notes=notes)

        current_text = query.text
        steps: list[RefinementStep] = []

        normalized, norm_steps = apply_normalization(
            current_text,
            lowercase=self.config.lowercase,
        )
        steps.extend(norm_steps)
        current_text = normalized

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

        if self.config.static_expansion_enabled():
            expanded = self._safe_expand(current_text)
            if expanded != current_text:
                steps.append(
                    RefinementStep(
                        name="synonym_expansion_static",
                        before=current_text,
                        after=expanded,
                    )
                )
                current_text = expanded
                notes.append(
                    "Phase 1 static synonym expansion (append-only, "
                    f"max={self.config.max_expansions})"
                )

        if self.config.enable_rewriting:
            rewritten = normalize_whitespace(current_text)
            if rewritten != current_text:
                steps.append(
                    RefinementStep(name="rewrite", before=current_text, after=rewritten)
                )
                current_text = rewritten

        refined = Query(query_id=query.query_id, text=current_text)
        if not steps:
            notes.append("no changes applied")

        return ExpandedQuery(
            original=query,
            query=refined,
            steps=steps,
            notes=notes,
            metadata={"strategy": "rule_based"},
        )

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

    def _build_spell_corrector(self) -> SpellCorrector:
        if self.config.enable_spell_correction:
            return RuleBasedSpellCorrector()
        return PassthroughSpellCorrector()

    def _build_synonym_expander(self) -> SynonymExpander:
        if self.config.static_expansion_enabled():
            return StaticSynonymExpander()
        return PassthroughSynonymExpander()
