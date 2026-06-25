"""Query refinement services for spell correction and expansion."""

from query_refinement.base import (
    BaseQueryExpander,
    BaseQueryRefiner,
    ExpandedQuery,
    QueryExpander,
    QueryRefiner,
    RefinedQuery,
    RefinementStep,
    SpellCorrector,
    SynonymExpander,
)
from query_refinement.normalization import apply_normalization, normalize_whitespace
from query_refinement.query_refiner import (
    PassthroughQueryRefiner,
    QueryRefinerService,
    RefinementConfig,
    create_query_refiner,
)
from query_refinement.prf_context import PRFContext
from query_refinement.prf_feedback import FeedbackDocument
from query_refinement.prf_adapter import PRF_LEXICAL_MODELS, classify_prf_model_support
from query_refinement.prf_diagnostics import (
    PRFDistributionDiagnostic,
    PRFModelSupportReport,
    diagnose_prf_distribution_from_metadata,
    diagnose_prf_model_support,
)
from query_refinement.prf_distribution import (
    PRFDistributionModel,
    PRFTermEntry,
    build_pseudo_relevance_distribution,
)
from query_refinement.prf_expander import (
    PRFExpansionResult,
    PRFExpander,
    PRFQueryExpander,
    PRF_EXECUTION_ORDER,
    PRF_ROLE,
    PRF_RERUN_OWNER,
    PRF_SECOND_PASS_EXECUTOR,
)
from query_refinement.embedding_context import EmbeddingExpansionContext
from query_refinement.embedding_diagnostics import (
    EmbeddingComparisonResult,
    compare_embedding_expansion_against_baseline,
    summarize_embedding_comparison,
)
from query_refinement.embedding_expander import (
    EmbeddingExpansionResult,
    EmbeddingQueryExpander,
    SemanticQueryExpander,
)
from query_refinement.refinement_config import (
    FULL_EXPANSION_ORDER,
    PHASE3_PRF_EXPANSION,
    PHASE4_EMBEDDING_EXPANSION,
    RuleBasedConfig,
    STACKED_EXPANSION_ORDER,
    SynonymSource,
)
from query_refinement.runtime_context import RefinementRuntimeContext
from query_refinement.rule_based import RuleBasedQueryExpander
from query_refinement.service import QueryRefinementService, create_query_refinement_service
from query_refinement.spell_corrector import (
    PassthroughSpellCorrector,
    RuleBasedSpellCorrector,
)
from query_refinement.synonym_expansion import (
    DEFAULT_MAX_SYNONYM_EXPANSIONS,
    Level2SynonymExpander,
    PassthroughSynonymExpander,
    StaticSynonymExpander,
    append_synonyms_deterministic,
    tokenize_query,
)
from query_refinement.validation import validate_query_refinement
from query_refinement.wordnet_expander import (
    GENERIC_WORDNET_TERMS,
    WordNetLexicalExpander,
    WordNetQueryExpander,
    WordNetResource,
    WordNetTokenCache,
)

# Backward-compatible re-exports for pipeline-owned PRF benchmarks (no execution in this package).
from pipeline.prf_diagnostics import (  # noqa: E402
    PRFComparisonResult,
    compare_prf_against_baseline,
    run_prf_model_matrix,
    summarize_prf_comparison,
)

__all__ = [
    "BaseQueryExpander",
    "BaseQueryRefiner",
    "DEFAULT_MAX_SYNONYM_EXPANSIONS",
    "ExpandedQuery",
    "FULL_EXPANSION_ORDER",
    "GENERIC_WORDNET_TERMS",
    "PassthroughQueryRefiner",
    "PassthroughSpellCorrector",
    "PassthroughSynonymExpander",
    "PRFComparisonResult",
    "PRFContext",
    "EmbeddingComparisonResult",
    "EmbeddingExpansionContext",
    "EmbeddingExpansionResult",
    "EmbeddingQueryExpander",
    "FeedbackDocument",
    "PRF_EXECUTION_ORDER",
    "PRFExpansionResult",
    "PRFExpander",
    "PRF_LEXICAL_MODELS",
    "PRFDistributionDiagnostic",
    "PRFDistributionModel",
    "PRFTermEntry",
    "PRFQueryExpander",
    "PRF_ROLE",
    "PRF_RERUN_OWNER",
    "PRF_SECOND_PASS_EXECUTOR",
    "PHASE3_PRF_EXPANSION",
    "PHASE4_EMBEDDING_EXPANSION",
    "Level2SynonymExpander",
    "QueryExpander",
    "QueryRefiner",
    "QueryRefinementService",
    "QueryRefinerService",
    "RefinedQuery",
    "RefinementConfig",
    "RefinementRuntimeContext",
    "RefinementStep",
    "RuleBasedConfig",
    "RuleBasedQueryExpander",
    "RuleBasedSpellCorrector",
    "SemanticQueryExpander",
    "STACKED_EXPANSION_ORDER",
    "SpellCorrector",
    "StaticSynonymExpander",
    "SynonymExpander",
    "SynonymSource",
    "WordNetLexicalExpander",
    "WordNetQueryExpander",
    "WordNetResource",
    "WordNetTokenCache",
    "append_synonyms_deterministic",
    "apply_normalization",
    "compare_embedding_expansion_against_baseline",
    "compare_prf_against_baseline",
    "create_query_refinement_service",
    "build_pseudo_relevance_distribution",
    "diagnose_prf_distribution_from_metadata",
    "diagnose_prf_model_support",
    "create_query_refiner",
    "normalize_whitespace",
    "run_prf_model_matrix",
    "summarize_embedding_comparison",
    "summarize_prf_comparison",
    "tokenize_query",
    "validate_query_refinement",
]
