"""Query refinement service orchestrating expansion strategies."""

from __future__ import annotations

from typing import Any

import config
from query_refinement.base import (
    BaseQueryRefiner,
    ExpandedQuery,
    QueryExpander,
)
from query_refinement.embedding_expander import EmbeddingQueryExpander
from query_refinement.prf_expander import PRFQueryExpander
from query_refinement.refinement_config import (
    FULL_EXPANSION_ORDER,
    STACKED_EXPANSION_ORDER,
    RefinementConfig,
)
from query_refinement.rule_based import RuleBasedQueryExpander
from query_refinement.wordnet_expander import WordNetQueryExpander
from utils.schemas import Query

BOTH_MODE_EXPANSION_NOTE = (
    "expansion order (fixed): Phase 1 static synonyms → Phase 2 WordNet"
)
FULL_STACK_EXPANSION_NOTE = (
    "expansion order (fixed): Phase 1 static → Phase 2 WordNet "
    "→ Phase 4 embedding semantic → Phase 3 PRF"
)


def _to_query(query: Query | str, query_id: str = "query") -> Query:
    if isinstance(query, Query):
        return query
    return Query(query_id=query_id, text=query)


def _build_expanders(refinement_config: RefinementConfig) -> list[QueryExpander]:
    """Build expanders in fixed order: Phase 1 → 2 → 4 → 3."""
    refinement_config.emit_config_warnings()
    expanders: list[QueryExpander] = [
        RuleBasedQueryExpander(config=refinement_config),
    ]
    if refinement_config.wordnet_expansion_enabled():
        expanders.append(WordNetQueryExpander(config=refinement_config))
    if refinement_config.embedding_expansion_enabled():
        expanders.append(EmbeddingQueryExpander(config=refinement_config))
    if refinement_config.prf_expansion_enabled():
        expanders.append(PRFQueryExpander(config=refinement_config))
    return expanders


class QueryRefinementService(BaseQueryRefiner):
    """Orchestrates query expansion strategies behind a single service boundary.

    Fixed execution order (never reordered):
    1. Phase 1 rule-based — normalize, spell, static synonyms (if enabled), rewrite
    2. Phase 2 WordNet — synonyms → hypernyms → hyponyms (if enabled)
    3. Phase 4 embedding — semantic neighbors in embedding space (if enabled + context)
    4. Phase 3 PRF — feedback from top-K retrieved documents (if enabled + context)
    """

    def __init__(
        self,
        config: RefinementConfig | None = None,
        rule_based: RuleBasedQueryExpander | None = None,
        wordnet: WordNetQueryExpander | None = None,
        embedding: EmbeddingQueryExpander | None = None,
        prf: PRFQueryExpander | None = None,
        expanders: list[QueryExpander] | None = None,
    ) -> None:
        self.config = config or RefinementConfig()
        if expanders is not None:
            self._expanders = expanders
        else:
            built = _build_expanders(self.config)
            if rule_based is not None:
                built[0] = rule_based
            if wordnet is not None and self.config.wordnet_expansion_enabled():
                index = 1
                if len(built) > index:
                    built[index] = wordnet
                else:
                    built.append(wordnet)
            if embedding is not None and self.config.embedding_expansion_enabled():
                for idx, expander in enumerate(built):
                    if isinstance(expander, EmbeddingQueryExpander):
                        built[idx] = embedding
                        break
                else:
                    built.append(embedding)
            if prf is not None and self.config.prf_expansion_enabled():
                built.append(prf)
            self._expanders = built

    def refine(self, query: Query | str, **kwargs: Any) -> ExpandedQuery:
        """Refine a query using the configured expansion strategies."""
        original = _to_query(query, query_id=kwargs.get("query_id", "query"))
        return self._apply_expanders(original, kwargs.get("context"))

    def refine_text(self, query_text: str, query_id: str = "query") -> str:
        """Convenience helper returning only the refined query text."""
        return self.refine(Query(query_id=query_id, text=query_text)).query.text

    def _apply_expanders(
        self,
        query: Query,
        context: Any | None,
    ) -> ExpandedQuery:
        current = query
        all_steps: list = []
        all_notes: list[str] = []
        metadata: dict[str, Any] = {}

        if self.config.prf_expansion_enabled() or self.config.embedding_expansion_enabled():
            all_notes.append(FULL_STACK_EXPANSION_NOTE)
            metadata["expansion_order"] = list(FULL_EXPANSION_ORDER)
        elif self._both_mode_active():
            all_notes.append(BOTH_MODE_EXPANSION_NOTE)
            metadata["expansion_order"] = list(STACKED_EXPANSION_ORDER)

        for expander in self._expanders:
            result = expander.expand(current, context=context)
            all_steps.extend(result.steps)
            all_notes.extend(result.notes)
            metadata.update(result.metadata)
            current = result.query

        return ExpandedQuery(
            original=query,
            query=current,
            steps=all_steps,
            notes=all_notes,
            metadata=metadata,
        )

    def _both_mode_active(self) -> bool:
        return (
            self.config.synonym_source == "both"
            and self.config.static_expansion_enabled()
            and self.config.wordnet_expansion_enabled()
        )


def create_query_refinement_service(
    refinement_config: RefinementConfig | None = None,
) -> QueryRefinementService:
    """Factory using project defaults from config when available."""
    if refinement_config is None:
        defaults = getattr(config, "QUERY_REFINEMENT", {})
        refinement_config = RefinementConfig(
            enable_spell_correction=defaults.get("enable_spell_correction", True),
            enable_synonym_expansion=defaults.get("enable_synonym_expansion", False),
            enable_wordnet_expansion=defaults.get("enable_wordnet_expansion", False),
            enable_embedding_expansion=defaults.get("enable_embedding_expansion", False),
            enable_prf=defaults.get("enable_prf", False),
            synonym_source=defaults.get("synonym_source", "static"),
            enable_rewriting=defaults.get("enable_rewriting", True),
            max_expansions=defaults.get("max_expansions", 2),
            max_expansions_per_token=defaults.get("max_expansions_per_token", 1),
            lowercase=defaults.get("lowercase", True),
            prf_top_k=defaults.get("prf_top_k", 10),
            prf_expansion_size=defaults.get("prf_expansion_size", 5),
            prf_alpha=defaults.get("prf_alpha", 0.7),
            prf_beta=defaults.get("prf_beta", 0.3),
            prf_min_term_frequency=defaults.get("prf_min_term_frequency", 2),
            prf_min_idf=defaults.get("prf_min_idf", 1.0),
            prf_max_query_growth_ratio=defaults.get("prf_max_query_growth_ratio", 1.5),
            prf_enabled_models=tuple(defaults.get("prf_enabled_models", ("tfidf", "bm25"))),
            prf_fallback_to_original=defaults.get("prf_fallback_to_original", True),
            prf_rerun_search=defaults.get("prf_rerun_search", False),
            prf_reject_without_improvement=defaults.get("prf_reject_without_improvement", False),
            embedding_expansion_size=defaults.get("embedding_expansion_size", 3),
            embedding_neighbor_pool=defaults.get("embedding_neighbor_pool", 20),
            embedding_max_query_growth_ratio=defaults.get(
                "embedding_max_query_growth_ratio", 1.5
            ),
            embedding_min_relative_similarity=defaults.get(
                "embedding_min_relative_similarity", 0.7
            ),
            embedding_fallback_to_original=defaults.get("embedding_fallback_to_original", True),
        )
    return QueryRefinementService(config=refinement_config)
