"""Explicit configuration for query refinement phases."""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Literal

from query_refinement.synonym_expansion import DEFAULT_MAX_SYNONYM_EXPANSIONS

SynonymSource = Literal["static", "wordnet", "both"]

DEFAULT_MAX_EXPANSIONS_PER_TOKEN = 1

# Fixed execution order when synonym_source="both" (Option A).
# Phase 1 static synonyms always run before Phase 2 WordNet expansion.
PHASE1_STATIC_EXPANSION = "phase1_static"
PHASE2_WORDNET_EXPANSION = "phase2_wordnet"
PHASE3_PRF_EXPANSION = "phase3_prf"
PHASE4_EMBEDDING_EXPANSION = "phase4_embedding"
STACKED_EXPANSION_ORDER: tuple[str, ...] = (
    PHASE1_STATIC_EXPANSION,
    PHASE2_WORDNET_EXPANSION,
)
FULL_EXPANSION_ORDER: tuple[str, ...] = STACKED_EXPANSION_ORDER + (
    PHASE4_EMBEDDING_EXPANSION,
    PHASE3_PRF_EXPANSION,
)

DEFAULT_EMBEDDING_EXPANSION_SIZE = 3
DEFAULT_EMBEDDING_NEIGHBOR_POOL = 20
DEFAULT_EMBEDDING_MAX_QUERY_GROWTH_RATIO = 1.5
DEFAULT_EMBEDDING_MIN_RELATIVE_SIMILARITY = 0.7

DEFAULT_PRF_TOP_K = 10
DEFAULT_PRF_EXPANSION_SIZE = 5
DEFAULT_PRF_ALPHA = 0.7
DEFAULT_PRF_BETA = 0.3
DEFAULT_PRF_MIN_TERM_FREQUENCY = 2
DEFAULT_PRF_MAX_QUERY_GROWTH_RATIO = 1.5
DEFAULT_PRF_MIN_IDF = 1.0
# Lexical retrievers only; embedding/hybrid lack token-level feedback unless a lexical profile is injected.
DEFAULT_PRF_ENABLED_MODELS: tuple[str, ...] = ("tfidf", "bm25")


@dataclass
class RefinementConfig:
    """Configuration for query refinement phases.

    Phase order when stacked (fixed):
    1. Phase 1 rule-based static synonyms
    2. Phase 2 WordNet
    3. Phase 4 embedding semantic expansion (requires ``EmbeddingExpansionContext``)
    4. Phase 3 PRF (requires ``PRFContext`` via ``refine(..., context=...)``)

    When ``synonym_source="both"``, Phase 1 static runs before Phase 2 WordNet.
    """

    enable_spell_correction: bool = True
    enable_synonym_expansion: bool = False
    enable_wordnet_expansion: bool = False
    enable_embedding_expansion: bool = False
    enable_prf: bool = False
    synonym_source: SynonymSource = "static"
    enable_rewriting: bool = True
    max_expansions: int = DEFAULT_MAX_SYNONYM_EXPANSIONS
    max_expansions_per_token: int = DEFAULT_MAX_EXPANSIONS_PER_TOKEN
    lowercase: bool = True
    prf_top_k: int = DEFAULT_PRF_TOP_K
    prf_expansion_size: int = DEFAULT_PRF_EXPANSION_SIZE
    prf_alpha: float = DEFAULT_PRF_ALPHA  # min relative score vs top PRF term (anti-drift)
    prf_beta: float = DEFAULT_PRF_BETA  # global multiplier on feedback term scores
    prf_min_term_frequency: int = DEFAULT_PRF_MIN_TERM_FREQUENCY
    prf_min_idf: float = DEFAULT_PRF_MIN_IDF
    prf_max_query_growth_ratio: float = DEFAULT_PRF_MAX_QUERY_GROWTH_RATIO
    prf_enabled_models: tuple[str, ...] = DEFAULT_PRF_ENABLED_MODELS
    prf_fallback_to_original: bool = True
    prf_rerun_search: bool = False  # deprecated: ignored; pipeline executes second pass
    prf_reject_without_improvement: bool = False
    embedding_expansion_size: int = DEFAULT_EMBEDDING_EXPANSION_SIZE
    embedding_neighbor_pool: int = DEFAULT_EMBEDDING_NEIGHBOR_POOL
    embedding_max_query_growth_ratio: float = DEFAULT_EMBEDDING_MAX_QUERY_GROWTH_RATIO
    embedding_min_relative_similarity: float = DEFAULT_EMBEDDING_MIN_RELATIVE_SIMILARITY
    embedding_fallback_to_original: bool = True

    def __post_init__(self) -> None:
        if self.max_expansions < 0:
            self.max_expansions = 0
        if self.max_expansions_per_token < 0:
            self.max_expansions_per_token = 0
        if self.prf_top_k < 0:
            self.prf_top_k = 0
        if self.prf_expansion_size < 0:
            self.prf_expansion_size = 0
        if self.prf_min_term_frequency < 1:
            self.prf_min_term_frequency = 1
        if self.embedding_expansion_size < 0:
            self.embedding_expansion_size = 0
        if self.embedding_neighbor_pool < 0:
            self.embedding_neighbor_pool = 0

    def static_expansion_enabled(self) -> bool:
        """Return True when Phase 1 static synonym expansion should run."""
        return self.enable_synonym_expansion and self.synonym_source in ("static", "both")

    def wordnet_expansion_enabled(self) -> bool:
        """Return True when Phase 2 WordNet expansion should run."""
        return self.enable_wordnet_expansion and self.synonym_source in ("wordnet", "both")

    def prf_expansion_enabled(self) -> bool:
        """Return True when Phase 3 PRF expansion should run."""
        return self.enable_prf

    def embedding_expansion_enabled(self) -> bool:
        """Return True when Phase 4 embedding semantic expansion should run."""
        return self.enable_embedding_expansion

    def collect_config_warnings(self) -> list[str]:
        """Return explicit warnings for inconsistent synonym configuration."""
        messages: list[str] = []

        if self.synonym_source == "wordnet" and not self.enable_wordnet_expansion:
            messages.append(
                "synonym_source='wordnet' requires enable_wordnet_expansion=True; "
                "WordNet will not run."
            )

        if self.synonym_source == "static" and self.enable_wordnet_expansion:
            messages.append(
                "enable_wordnet_expansion=True has no effect when synonym_source='static'; "
                "set synonym_source to 'wordnet' or 'both'."
            )

        if self.synonym_source == "both":
            if not self.enable_synonym_expansion:
                messages.append(
                    "synonym_source='both' requires enable_synonym_expansion=True "
                    "for Phase 1 static expansion."
                )
            if not self.enable_wordnet_expansion:
                messages.append(
                    "synonym_source='both' requires enable_wordnet_expansion=True "
                    "for Phase 2 WordNet expansion."
                )

        if self.synonym_source in ("static", "both") and not self.enable_synonym_expansion:
            if self.synonym_source == "both":
                pass  # already warned above
            elif self.synonym_source == "static" and self.enable_wordnet_expansion:
                pass  # already warned above

        return messages

    def emit_config_warnings(self) -> list[str]:
        """Emit configuration warnings and return the messages."""
        messages = self.collect_config_warnings()
        for message in messages:
            warnings.warn(message, UserWarning, stacklevel=3)
        return messages


# Backward-compatible alias.
RuleBasedConfig = RefinementConfig
