"""Self-contained validation for query refinement Phase 0, Phase 1, and Phase 2.

Run locally:
    python -m query_refinement.validation
"""

from __future__ import annotations

import warnings
from typing import Any

from query_refinement.base import ExpandedQuery
from query_refinement.normalization import apply_normalization
from query_refinement.query_refiner import RefinementConfig, create_query_refiner
from query_refinement.refinement_config import STACKED_EXPANSION_ORDER
from query_refinement.rule_based import RuleBasedQueryExpander
from query_refinement.service import QueryRefinementService
from query_refinement.spell_corrector import RuleBasedSpellCorrector
from query_refinement.synonym_expansion import (
    StaticSynonymExpander,
    append_synonyms_deterministic,
    tokenize_query,
)
from query_refinement.wordnet_expander import (
    WordNetLexicalExpander,
    WordNetQueryExpander,
    WordNetResource,
    is_valid_wordnet_candidate,
)
from utils.schemas import Query


def _count_appended_terms(original: str, expanded: str) -> int:
    if expanded == original:
        return 0
    original_tokens = tokenize_query(original)
    expanded_tokens = tokenize_query(expanded)
    return max(0, len(expanded_tokens) - len(original_tokens))


def _original_tokens_preserved(original: str, expanded: str) -> bool:
    original_tokens = tokenize_query(original)
    expanded_tokens = tokenize_query(expanded)
    if not original_tokens:
        return expanded == original
    expanded_set = set(expanded_tokens)
    return all(token in expanded_set for token in original_tokens)


def validate_phase0_interface() -> None:
    """Confirm the unified base interface is importable and usable."""
    from query_refinement import base as base_module

    required = (
        "ExpandedQuery",
        "RefinementStep",
        "QueryExpander",
        "QueryRefiner",
        "RefinedQuery",
    )
    for name in required:
        if not hasattr(base_module, name):
            raise ValueError(f"Missing contract symbol: {name}")

    sample = ExpandedQuery(
        original=Query(query_id="q", text="hello"),
        query=Query(query_id="q", text="hello"),
    )
    if sample.changed:
        raise ValueError("ExpandedQuery.changed must be False when text is unchanged")


def validate_phase1_rule_based_pipeline() -> None:
    """Verify the rule-based pipeline is deterministic and ordered."""
    query = Query(query_id="q_phase1", text="  Teh   SERACH  ")
    expander = RuleBasedQueryExpander(
        config=RefinementConfig(
            enable_spell_correction=True,
            enable_synonym_expansion=False,
            enable_rewriting=True,
            lowercase=True,
        )
    )

    first = expander.expand(query)
    second = expander.expand(query)
    if first.query.text != second.query.text:
        raise ValueError("Rule-based pipeline must be deterministic")

    step_names = [step.name for step in first.steps]
    for expected in ("normalize", "lowercase", "spell_correction"):
        if expected not in step_names:
            raise ValueError(f"Missing expected step in pipeline: {expected}")

    if "teh" in first.query.text or "serach" in first.query.text:
        raise ValueError("Spell correction should replace known typos")

    empty = expander.expand(Query(query_id="empty", text="   "))
    if empty.changed or empty.query.text.strip():
        raise ValueError("Empty query must remain safe and unchanged")


def validate_phase1_step_isolation() -> None:
    """Confirm Phase 1 modules stay isolated from WordNet."""
    import query_refinement.synonym_expansion as synonym_module

    text, _steps = apply_normalization("  Hello   WORLD  ", lowercase=True)
    if text != "hello world":
        raise ValueError("Normalization module should handle whitespace and lowercase")

    corrector = RuleBasedSpellCorrector()
    if corrector.correct("teh serach") != "the search":
        raise ValueError("Spell corrector should only apply typo dictionary")

    static = StaticSynonymExpander()
    if static.expand("search", max_expansions=1) == "search":
        raise ValueError("Static synonym expander should append curated synonyms")

    if hasattr(synonym_module, "WordNetSynonymExpander"):
        raise ValueError("Phase 1 synonym_expansion must not define WordNet classes")


def validate_synonym_append_only_strategy() -> None:
    """Verify synonym expansion is append-only, deduplicated, and deterministic."""
    original = "search document"
    expander = StaticSynonymExpander()

    first = expander.expand(original, max_expansions=2)
    second = expander.expand(original, max_expansions=2)
    if first != second:
        raise ValueError("Synonym expansion output must be deterministic")

    if not first.startswith(original):
        raise ValueError("Synonym expansion must be append-only")

    if not _original_tokens_preserved(original, first):
        raise ValueError("Original query tokens must remain present after expansion")

    if _count_appended_terms(original, first) > 2:
        raise ValueError("Synonym expansion must respect max_expansions")

    duplicate_candidate = append_synonyms_deterministic(
        "search retrieval",
        ["retrieval", "lookup"],
        max_expansions=3,
    )
    if duplicate_candidate.count("retrieval") > 1:
        raise ValueError("Duplicate synonyms must be skipped deterministically")


def validate_config_explicitness() -> None:
    """Confirm non-static synonym modes are not silently coerced."""
    config = RefinementConfig(
        enable_spell_correction=False,
        enable_synonym_expansion=True,
        synonym_source="wordnet",
        enable_wordnet_expansion=False,
        enable_rewriting=False,
        lowercase=True,
    )
    warnings_list = config.collect_config_warnings()
    if not any("enable_wordnet_expansion=True" in message for message in warnings_list):
        raise ValueError("wordnet source without enable flag must produce an explicit warning")

    if config.wordnet_expansion_enabled():
        raise ValueError("WordNet must not run when enable_wordnet_expansion=False")

    static_only = RefinementConfig(
        enable_synonym_expansion=True,
        enable_wordnet_expansion=True,
        synonym_source="static",
    )
    static_warnings = static_only.collect_config_warnings()
    if not static_warnings:
        raise ValueError("wordnet enabled with static source must warn explicitly")
    if static_only.wordnet_expansion_enabled():
        raise ValueError("WordNet must not run when synonym_source='static'")


def validate_phase2_wordnet_expansion() -> None:
    """Verify Phase 2 WordNet expansion behavior."""
    lexical = WordNetLexicalExpander(max_per_token=1)
    query_text = "query document"

    first = lexical.expand(query_text, max_expansions=2)
    second = lexical.expand(query_text, max_expansions=2)
    if first != second:
        raise ValueError("WordNet expansion must be deterministic")

    if not _original_tokens_preserved(query_text, first):
        raise ValueError("WordNet expansion must preserve original query tokens")

    if not first.startswith(query_text):
        raise ValueError("WordNet expansion must be append-only")

    appended = _count_appended_terms(query_text, first)
    if appended > 2:
        raise ValueError("WordNet expansion must respect max_expansions")

    expanded_tokens = tokenize_query(first)
    if len(expanded_tokens) != len(set(expanded_tokens)):
        raise ValueError("WordNet expansion must deduplicate terms")

    for generic in ("thing", "object", "entity", "vehicle"):
        if is_valid_wordnet_candidate(generic, "car", {"car"}):
            raise ValueError(f"Generic term '{generic}' must be filtered from WordNet candidates")

    expander = WordNetQueryExpander(
        config=RefinementConfig(
            enable_wordnet_expansion=True,
            synonym_source="wordnet",
            max_expansions=2,
        )
    )
    result = expander.expand(Query(query_id="q_wn", text="query"))
    if result.metadata.get("strategy") != "wordnet":
        raise ValueError("WordNetQueryExpander must be distinct from Phase 1")

    static_refiner = create_query_refiner(
        refinement_config=RefinementConfig(
            enable_spell_correction=False,
            enable_synonym_expansion=True,
            synonym_source="static",
            enable_rewriting=False,
            lowercase=True,
            max_expansions=1,
        )
    )
    static_result = static_refiner.refine(Query(query_id="q_static", text="search"))
    if "retrieval" not in static_result.query.text and "lookup" not in static_result.query.text:
        raise ValueError("Phase 1 static expansion must remain independent from WordNet")

    WordNetResource.reset_for_tests()
    WordNetResource._available = False  # noqa: SLF001
    fallback = WordNetLexicalExpander()
    unavailable_text = fallback.expand("query", max_expansions=1)
    if unavailable_text != "query":
        raise ValueError("Missing WordNet resources must fail safe without changing query")
    if fallback.last_mode != "unavailable":
        raise ValueError("Unavailable WordNet must expose a clear diagnostic mode")
    WordNetResource.reset_for_tests()


def validate_both_mode_expansion_order() -> None:
    """Verify synonym_source='both' runs Phase 1 static before Phase 2 WordNet."""
    if STACKED_EXPANSION_ORDER != ("phase1_static", "phase2_wordnet"):
        raise ValueError("STACKED_EXPANSION_ORDER must be phase1_static then phase2_wordnet")

    stacked = create_query_refiner(
        refinement_config=RefinementConfig(
            enable_spell_correction=False,
            enable_synonym_expansion=True,
            enable_wordnet_expansion=True,
            synonym_source="both",
            enable_rewriting=False,
            lowercase=True,
            max_expansions=2,
        )
    )
    query = Query(query_id="q_both_order", text="search query")
    first = stacked.refine(query)
    second = stacked.refine(query)
    if first.query.text != second.query.text:
        raise ValueError("both-mode combined expansion must be deterministic")

    if first.metadata.get("expansion_order") != list(STACKED_EXPANSION_ORDER):
        raise ValueError("both-mode result must expose fixed expansion_order metadata")

    order_note = "Phase 1 static synonyms → Phase 2 WordNet"
    if not any(order_note in note for note in first.notes):
        raise ValueError("both-mode result must document the fixed expansion order")

    step_names = [step.name for step in first.steps]
    if "synonym_expansion_static" not in step_names:
        raise ValueError("both mode must run Phase 1 static expansion")

    if "synonym_expansion_static" in step_names and "wordnet_expansion" in step_names:
        static_idx = step_names.index("synonym_expansion_static")
        wordnet_idx = step_names.index("wordnet_expansion")
        if static_idx > wordnet_idx:
            raise ValueError("both mode must apply static synonyms before WordNet")


def validate_wordnet_token_cache() -> None:
    """Verify WordNet lookups are cached per token on the expander instance."""
    if not WordNetResource.is_available():
        return

    expander = WordNetLexicalExpander(max_per_token=1)
    first = expander.expand("query document", max_expansions=2)
    stats_after_first = expander.cache_stats()
    second = expander.expand("query document", max_expansions=2)

    if first != second:
        raise ValueError("Cached WordNet expansion must remain deterministic")

    stats_after_second = expander.cache_stats()
    if stats_after_second["hits"] <= stats_after_first["hits"]:
        raise ValueError(
            "Repeated query must reuse WordNet token cache (expected cache hits to increase)"
        )

    expander.expand("query", max_expansions=1)
    stats_after_partial = expander.cache_stats()
    if stats_after_partial["synonym_tokens"] < 1:
        raise ValueError("WordNet token cache must store per-token lookup results")


def validate_phase2_stacked_modes() -> None:
    """Verify Phase 1, Phase 2, and stacked orchestration."""
    phase2_only = create_query_refiner(
        refinement_config=RefinementConfig(
            enable_spell_correction=False,
            enable_synonym_expansion=False,
            enable_wordnet_expansion=True,
            synonym_source="wordnet",
            enable_rewriting=False,
            lowercase=True,
            max_expansions=1,
        )
    )
    phase2_result = phase2_only.refine(Query(query_id="q_p2", text="query"))
    if "wordnet" not in " ".join(phase2_result.notes).lower() and phase2_result.query.text == "query":
        if WordNetResource.is_available():
            raise ValueError("Phase 2 only mode should apply WordNet when resources exist")

    stacked = create_query_refiner(
        refinement_config=RefinementConfig(
            enable_spell_correction=False,
            enable_synonym_expansion=True,
            enable_wordnet_expansion=True,
            synonym_source="both",
            enable_rewriting=False,
            lowercase=True,
            max_expansions=1,
        )
    )
    stacked_result = stacked.refine(Query(query_id="q_both", text="search query"))
    step_names = [step.name for step in stacked_result.steps]
    if "synonym_expansion_static" not in step_names:
        raise ValueError("Stacked mode must run Phase 1 static expansion")
    if WordNetResource.is_available() and "wordnet_expansion" not in step_names:
        if stacked_result.query.text != "search query":
            pass
        elif _count_appended_terms("search query", stacked_result.query.text) == 0:
            raise ValueError("Stacked mode should attempt WordNet when resources exist")


def _build_prf_corpus_stack() -> tuple[Any, Any, dict[str, Any], dict[str, float] | None]:
    """Build corpus data for PRF validation (retriever used only outside PRF)."""
    from pipeline.prf_orchestration import build_idf_weights_from_retriever
    from preprocessing.preprocessing_manager import lexical_profile_from_preprocessor
    from preprocessing.text_preprocessor import TextPreprocessor
    from retrieval.tfidf_retriever import TfidfRetriever
    from utils.schemas import Document

    docs = [
        Document("d1", "information retrieval vector space model"),
        Document("d2", "query expansion pseudo relevance feedback"),
        Document("d3", "bm25 probabilistic ranking retrieval"),
        Document("d4", "tf idf weighting document terms"),
    ]
    profile = lexical_profile_from_preprocessor(TextPreprocessor())
    tokenized = [profile.process_document(doc.text) for doc in docs]
    retriever = TfidfRetriever(text_profile=profile)
    retriever.fit(docs, tokenized)
    documents = {doc.doc_id: doc for doc in docs}
    idf_weights = build_idf_weights_from_retriever(retriever)
    return retriever, profile, documents, idf_weights


class _ForbiddenSearchRetriever:
    """Runtime guard: raises if PRF layer touches retriever.search."""

    def search(self, *_args: Any, **_kwargs: Any) -> list:
        raise RuntimeError(
            "retriever.search called inside query_refinement PRF layer "
            "(PRF must be transformer-only)"
        )

    def __getattr__(self, name: str) -> Any:
        raise RuntimeError(
            f"retriever.{name} accessed inside query_refinement PRF layer "
            "(PRF must not reference retriever)"
        )


def _pipeline_feedback_for_query(
    retriever: Any,
    documents: dict[str, Any],
    profile: Any,
    query_text: str,
    *,
    top_k: int,
) -> list:
    """Execute first-pass retrieval outside PRF and normalize to FeedbackDocument."""
    from pipeline.prf_orchestration import search_results_to_feedback_documents

    raw = retriever.search(query_text, top_k=top_k)
    return search_results_to_feedback_documents(
        raw,
        documents,
        text_profile=profile,
    )


def _synthetic_prf_context(
    *,
    profile: Any,
    documents: dict[str, Any],
    feedback_documents: list,
    idf_weights: dict[str, float] | None = None,
    model_name: str = "tfidf",
) -> Any:
    """Build a data-only PRFContext (no retriever instance required)."""
    from query_refinement.prf_context import PRFContext

    return PRFContext(
        model_name=model_name,
        documents=documents,
        text_profile=profile,
        feedback_documents=feedback_documents,
        idf_weights=idf_weights,
        retriever=None,
    )


def validate_phase3_prf_expansion() -> None:
    """Verify PRF is deterministic, bounded, and transformer-only."""
    from query_refinement.prf_expander import PRFExpander, PRF_ROLE, is_valid_prf_term
    from query_refinement.refinement_config import FULL_EXPANSION_ORDER

    retriever, profile, documents, idf_weights = _build_prf_corpus_stack()
    query_text = "retrieval feedback"
    feedback = _pipeline_feedback_for_query(
        retriever, documents, profile, query_text, top_k=3
    )
    context = _synthetic_prf_context(
        profile=profile,
        documents=documents,
        feedback_documents=feedback,
        idf_weights=idf_weights,
    )
    config = RefinementConfig(
        enable_spell_correction=False,
        enable_synonym_expansion=False,
        enable_wordnet_expansion=False,
        enable_prf=True,
        enable_rewriting=False,
        prf_top_k=3,
        prf_expansion_size=3,
        prf_min_term_frequency=1,
        prf_enabled_models=("tfidf",),
    )
    expander = PRFExpander(config)
    query_text = "retrieval feedback"

    first = expander.expand_text(query_text, context)
    second = expander.expand_text(query_text, context)
    if first.expanded_text != second.expanded_text:
        raise ValueError("PRF expansion must be deterministic for the same query and corpus")

    if not _original_tokens_preserved(query_text, first.expanded_text):
        raise ValueError("PRF must preserve original query terms")

    if first.expanded_text != query_text and not first.expanded_text.startswith(query_text):
        raise ValueError("PRF must be append-only")

    appended = _count_appended_terms(query_text, first.expanded_text)
    if appended > config.prf_expansion_size:
        raise ValueError("PRF must respect prf_expansion_size")

    if not is_valid_prf_term("thing", set(tokenize_query(query_text))):
        pass
    else:
        raise ValueError("PRF noise filter must reject generic terms")

    if FULL_EXPANSION_ORDER[-1] != "phase3_prf":
        raise ValueError("FULL_EXPANSION_ORDER must end with phase3_prf")
    if "phase4_embedding" not in FULL_EXPANSION_ORDER:
        raise ValueError("FULL_EXPANSION_ORDER must include phase4_embedding before PRF")

    no_context = expander.expand_text(query_text, None)
    if no_context.applied:
        raise ValueError("PRF must not run without PRFContext")
    if no_context.expanded_text != query_text:
        raise ValueError("PRF without context must return the original query")

    if not first.metadata.get("prf_first_pass_completed"):
        raise ValueError("PRF must record pipeline-supplied first-pass feedback")

    if first.metadata.get("prf_role") != PRF_ROLE:
        raise ValueError("PRF metadata must declare transformer_only role")

    trace = first.metadata.get("prf_execution_trace", [])
    if trace and trace[0] == "first_retrieval":
        raise ValueError("PRF must not execute first_retrieval internally")


def validate_prf_transformer_only_no_retrieval() -> None:
    """Runtime check: PRF expand never calls retriever.search or touches retriever."""
    from query_refinement.prf_context import PRFContext
    from query_refinement.prf_expander import PRFExpander, PRF_ROLE, PRF_SECOND_PASS_EXECUTOR

    retriever, profile, documents, idf_weights = _build_prf_corpus_stack()
    query_text = "retrieval feedback"
    feedback = _pipeline_feedback_for_query(
        retriever, documents, profile, query_text, top_k=3
    )

    context = _synthetic_prf_context(
        profile=profile,
        documents=documents,
        feedback_documents=feedback,
        idf_weights=idf_weights,
    )
    config = RefinementConfig(
        enable_prf=True,
        enable_rewriting=False,
        prf_top_k=3,
        prf_expansion_size=2,
        prf_min_term_frequency=1,
        prf_enabled_models=("tfidf",),
    )
    result = PRFExpander(config).expand_text(query_text, context)

    if result.metadata.get("prf_role") != PRF_ROLE:
        raise ValueError("PRF must declare transformer_only role")

    no_feedback_ctx = PRFContext(
        model_name="tfidf",
        documents=documents,
        text_profile=profile,
        feedback_documents=None,
        idf_weights=idf_weights,
        retriever=None,
    )
    skipped = PRFExpander(config).expand_text(query_text, no_feedback_ctx)
    if skipped.metadata.get("prf_status") != "missing_feedback_results":
        raise ValueError("PRF without feedback_results must skip with missing_feedback_results")

    if result.metadata.get("prf_second_pass_executor") != PRF_SECOND_PASS_EXECUTOR:
        raise ValueError("PRF must declare pipeline_orchestrator as second-pass executor")


def validate_prf_pipeline_second_pass() -> None:
    """Runtime check: second-pass search runs in pipeline only."""
    from pipeline.prf_orchestration import execute_prf_second_pass
    from query_refinement.prf_expander import PRFExpander, PRF_EXECUTION_ORDER

    retriever, profile, documents, idf_weights = _build_prf_corpus_stack()
    query_text = "retrieval feedback"
    feedback = _pipeline_feedback_for_query(
        retriever, documents, profile, query_text, top_k=3
    )

    class _SearchTracingRetriever:
        def __init__(self, inner: Any) -> None:
            self._inner = inner
            self.calls: list[str] = []

        @property
        def text_profile(self) -> Any:
            return self._inner.text_profile

        def search(self, query_text: str, top_k: int = 10, **kwargs: Any) -> list:
            self.calls.append(query_text)
            return self._inner.search(query_text, top_k=top_k, **kwargs)

    tracer = _SearchTracingRetriever(retriever)
    context = _synthetic_prf_context(
        profile=profile,
        documents=documents,
        feedback_documents=feedback,
        idf_weights=idf_weights,
    )

    config = RefinementConfig(
        enable_prf=True,
        enable_rewriting=False,
        prf_top_k=3,
        prf_expansion_size=2,
        prf_min_term_frequency=1,
        prf_enabled_models=("tfidf",),
    )
    result = PRFExpander(config).expand_text(query_text, context)

    if result.applied and not result.requires_second_search:
        raise ValueError("Applied PRF must signal requires_second_search=True")

    if list(PRF_EXECUTION_ORDER)[-1] != "rerun_plan_emitted":
        raise ValueError("PRF_EXECUTION_ORDER must end with rerun_plan_emitted")

    if result.applied:
        _, executed = execute_prf_second_pass(tracer, result, top_k=3)
        if not executed:
            raise ValueError("execute_prf_second_pass must run when requires_second_search=True")
        if len(tracer.calls) != 1 or tracer.calls[0] != result.expanded_text:
            raise ValueError("Second pass must search expanded query via pipeline orchestrator")


def validate_prf_execution_order() -> None:
    """Verify PRF consumes pipeline feedback only (no internal retrieval)."""
    from query_refinement.prf_expander import PRFExpander, PRF_SECOND_PASS_EXECUTOR

    retriever, profile, documents, idf_weights = _build_prf_corpus_stack()
    query_text = "retrieval feedback"
    feedback = _pipeline_feedback_for_query(
        retriever, documents, profile, query_text, top_k=3
    )
    context = _synthetic_prf_context(
        profile=profile,
        documents=documents,
        feedback_documents=feedback,
        idf_weights=idf_weights,
    )

    config = RefinementConfig(
        enable_prf=True,
        enable_rewriting=False,
        prf_top_k=3,
        prf_expansion_size=2,
        prf_min_term_frequency=1,
        prf_enabled_models=("tfidf",),
    )
    result = PRFExpander(config).expand_text(query_text, context)

    if not result.applied and result.requires_second_search:
        raise ValueError("Skipped PRF must signal requires_second_search=False")

    if result.metadata.get("prf_second_pass_executor") != PRF_SECOND_PASS_EXECUTOR:
        raise ValueError("PRF must declare pipeline as second-pass executor")


def validate_prf_rerun_ownership_unambiguous() -> None:
    """Verify PRF proposes expansion only; pipeline executes retrieval."""
    from query_refinement.prf_expander import PRFExpander, PRF_ROLE, PRF_SECOND_PASS_EXECUTOR

    retriever, profile, documents, idf_weights = _build_prf_corpus_stack()
    feedback = _pipeline_feedback_for_query(
        retriever, documents, profile, "retrieval feedback", top_k=3
    )
    context = _synthetic_prf_context(
        profile=profile,
        documents=documents,
        feedback_documents=feedback,
        idf_weights=idf_weights,
    )
    config = RefinementConfig(
        enable_prf=True,
        enable_rewriting=False,
        prf_top_k=3,
        prf_expansion_size=2,
        prf_min_term_frequency=1,
        prf_enabled_models=("tfidf",),
        prf_rerun_search=True,
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = PRFExpander(config).expand_text("retrieval feedback", context)

    if not any("prf_rerun_search is deprecated" in str(w.message) for w in caught):
        raise ValueError("Deprecated prf_rerun_search=True must warn and be ignored")

    if result.metadata.get("prf_role") != PRF_ROLE:
        raise ValueError("PRF must be transformer-only")

    if result.metadata.get("prf_second_pass_executor") != PRF_SECOND_PASS_EXECUTOR:
        raise ValueError("Second-pass execution must be owned by pipeline orchestrator")

    if result.applied:
        if result.metadata.get("requires_second_search") is not True:
            raise ValueError("Applied PRF metadata must include requires_second_search=True")
        if not result.prf_rerun_reason:
            raise ValueError("Applied PRF must include prf_rerun_reason")
    else:
        if result.metadata.get("requires_second_search") is not False:
            raise ValueError("Skipped PRF metadata must include requires_second_search=False")


def validate_prf_embedding_support_explicit() -> None:
    """Verify embedding retrieval is explicitly disabled, warned, and not treated as success."""
    import warnings as warn_module

    from query_refinement.prf_adapter import (
        PRF_EMBEDDING_DISABLED_MESSAGE,
        PRF_LEXICAL_MODELS,
        classify_prf_model_support,
    )
    from query_refinement.prf_context import PRFContext
    from query_refinement.prf_diagnostics import diagnose_prf_model_support
    from query_refinement.prf_expander import PRFExpander
    from preprocessing.preprocessing_manager import EmbeddingLightProfile
    from preprocessing.text_preprocessor import EmbeddingTextPreparer

    if "embedding" in PRF_LEXICAL_MODELS:
        raise ValueError("embedding must not be listed as a native PRF lexical model")

    default_models = RefinementConfig().prf_enabled_models
    if "embedding" in default_models:
        raise ValueError("embedding must be disabled in default prf_enabled_models")

    embedding_profile = EmbeddingLightProfile(EmbeddingTextPreparer())
    context = PRFContext(
        model_name="embedding",
        documents={},
        text_profile=embedding_profile,  # type: ignore[arg-type]
        feedback_documents=[],
        retriever=None,
    )
    report = diagnose_prf_model_support(context)
    if report.supported:
        raise ValueError("PRF must not report embedding as supported")
    if not report.explicitly_disabled:
        raise ValueError("embedding PRF report must mark explicitly_disabled=True")
    if report.user_message != PRF_EMBEDDING_DISABLED_MESSAGE:
        raise ValueError("embedding PRF must expose the canonical disable message")

    supported, reason = classify_prf_model_support(
        "embedding",
        enabled_models=("tfidf", "bm25", "embedding"),
        profile=embedding_profile,
    )
    if supported:
        raise ValueError("embedding without lexical profile must not be PRF-supported")
    if reason not in {"lexical_retrieval_only", "missing_lexical_profile"}:
        raise ValueError(f"unexpected embedding PRF rejection reason: {reason}")

    with warn_module.catch_warnings(record=True) as caught:
        warn_module.simplefilter("always")
        result = PRFExpander(RefinementConfig(enable_prf=True)).expand_text(
            "test query",
            context,
        )

    if not any(PRF_EMBEDDING_DISABLED_MESSAGE in str(w.message) for w in caught):
        raise ValueError("embedding PRF must emit an explicit UserWarning")
    if result.applied:
        raise ValueError("PRF must not apply for embedding retriever")
    if result.should_rerun_search:
        raise ValueError("embedding PRF must not signal second-pass retrieval")
    if result.expanded_text != "test query":
        raise ValueError("embedding PRF must preserve original query without silent merge")
    if not result.metadata.get("prf_explicitly_disabled"):
        raise ValueError("embedding PRF metadata must set prf_explicitly_disabled=True")
    if result.metadata.get("prf_fallback"):
        raise ValueError("embedding PRF must not mark prf_fallback as success path")
    if result.metadata.get("prf_status") != "disabled_embedding_lexical_only":
        raise ValueError("embedding PRF must use disabled_embedding_lexical_only status")


def validate_prf_alpha_and_anti_drift() -> None:
    """Verify alpha relative threshold and anti-drift filters reject weak terms."""
    from query_refinement.prf_expander import select_prf_terms

    scored = [("strong", 10.0), ("weak", 1.0), ("medium", 7.5)]
    strict = select_prf_terms(
        scored,
        expansion_size=3,
        alpha=0.8,
        min_idf=0.0,
        idf_weights=None,
    )
    if "weak" in strict or "medium" in strict:
        raise ValueError("alpha threshold must reject weak PRF terms")
    if "strong" not in strict:
        raise ValueError("alpha threshold must keep sufficiently strong PRF terms")

    idf_filtered = select_prf_terms(
        scored,
        expansion_size=3,
        alpha=0.1,
        min_idf=5.0,
        idf_weights={"strong": 6.0, "weak": 0.1, "medium": 4.0},
    )
    if "weak" in idf_filtered:
        raise ValueError("min_idf filter must reject low-IDF PRF terms")


def validate_prf_pseudo_relevance_distribution() -> None:
    """Verify document-weighted PRF uses a normalized pseudo relevance distribution."""
    from query_refinement.prf_adapter import WeightedFeedbackDoc
    from query_refinement.prf_distribution import (
        build_pseudo_relevance_distribution,
        distribution_probabilities_sum_to_one,
    )
    from query_refinement.prf_expander import PRFExpander, is_valid_prf_term

    feedback = [
        WeightedFeedbackDoc("d1", 1, 0.9, ["retrieval", "ranking", "feedback", "ranking"]),
        WeightedFeedbackDoc("d2", 2, 0.4, ["query", "expansion", "retrieval"]),
    ]
    query_tokens = ["retrieval", "feedback"]
    distribution = build_pseudo_relevance_distribution(
        query_tokens,
        feedback,
        min_term_frequency=1,
        beta=0.3,
        idf_weights={"ranking": 2.0, "expansion": 1.5},
        is_valid_term=is_valid_prf_term,
    )
    if not distribution.normalized:
        raise ValueError("PRF distribution must normalize when candidates exist")
    if not distribution_probabilities_sum_to_one(distribution):
        raise ValueError("PRF pseudo relevance probabilities must sum to 1")
    if len(distribution.document_weights) != 2:
        raise ValueError("PRF must expose per-document weights")
    if (
        distribution.document_weights[0]["normalized_weight"]
        <= distribution.document_weights[1]["normalized_weight"]
    ):
        raise ValueError("Higher-ranked feedback documents must receive larger weights")

    repeat = build_pseudo_relevance_distribution(
        query_tokens,
        feedback,
        min_term_frequency=1,
        beta=0.3,
        idf_weights={"ranking": 2.0, "expansion": 1.5},
        is_valid_term=is_valid_prf_term,
    )
    if [entry.term for entry in distribution.terms] != [
        entry.term for entry in repeat.terms
    ]:
        raise ValueError("PRF distribution ranking must be deterministic")

    retriever, profile, documents, idf_weights = _build_prf_corpus_stack()
    context = _synthetic_prf_context(
        profile=profile,
        documents=documents,
        feedback_documents=_pipeline_feedback_for_query(
            retriever, documents, profile, "retrieval feedback", top_k=3
        ),
        idf_weights=idf_weights,
    )
    config = RefinementConfig(
        enable_spell_correction=False,
        enable_synonym_expansion=False,
        enable_wordnet_expansion=False,
        enable_prf=True,
        enable_rewriting=False,
        prf_top_k=3,
        prf_expansion_size=2,
        prf_min_term_frequency=1,
        prf_enabled_models=("tfidf",),
    )
    result = PRFExpander(config).expand_text("retrieval feedback", context)
    if result.metadata.get("strategy") != "prf_pseudo_relevance_distribution":
        raise ValueError("PRF must declare pseudo relevance distribution strategy")
    trace = result.metadata.get("prf_execution_trace", [])
    if "document_weighting" not in trace:
        raise ValueError("PRF execution trace must include document_weighting")
    if "pseudo_relevance_distribution" not in trace:
        raise ValueError("PRF execution trace must include pseudo_relevance_distribution")
    if result.applied and not result.metadata.get("prf_term_distribution"):
        raise ValueError("Applied PRF must expose term distribution metadata")
    if result.applied and not result.metadata.get("prf_document_weights"):
        raise ValueError("Applied PRF must expose document weight breakdown")


def validate_prf_distribution_diagnostics() -> None:
    """Verify PRF distribution diagnostics explain candidates and rejections."""
    from query_refinement.prf_diagnostics import diagnose_prf_distribution_from_metadata
    from query_refinement.prf_expander import PRFExpander

    retriever, profile, documents, idf_weights = _build_prf_corpus_stack()
    context = _synthetic_prf_context(
        profile=profile,
        documents=documents,
        feedback_documents=_pipeline_feedback_for_query(
            retriever, documents, profile, "retrieval feedback", top_k=3
        ),
        idf_weights=idf_weights,
    )
    result = PRFExpander(
        RefinementConfig(
            enable_prf=True,
            enable_rewriting=False,
            prf_top_k=3,
            prf_expansion_size=2,
            prf_min_term_frequency=1,
            prf_enabled_models=("tfidf",),
        )
    ).expand_text("retrieval feedback", context)

    diagnostic = diagnose_prf_distribution_from_metadata(
        result.metadata,
        notes=result.notes,
    )
    if diagnostic.feedback_document_count <= 0:
        raise ValueError("PRF diagnostic must report feedback document count")
    if not diagnostic.top_candidates:
        raise ValueError("PRF diagnostic must expose top distribution candidates")

    from pipeline.prf_diagnostics import compare_prf_against_baseline
    from query_refinement.prf_context import PRFContext

    comparison = compare_prf_against_baseline(
        Query(query_id="q_prf_diag", text="retrieval feedback"),
        prf_context=PRFContext(
            model_name="tfidf",
            documents=documents,
            text_profile=profile,
            idf_weights=idf_weights,
            retriever=retriever,
        ),
        qrels={"q_prf_diag": {"d2": 1, "d1": 1}},
        k=3,
        refinement_config=RefinementConfig(
            enable_prf=True,
            enable_rewriting=False,
            prf_top_k=3,
            prf_expansion_size=2,
            prf_min_term_frequency=1,
            prf_enabled_models=("tfidf",),
        ),
    )
    if "prf_distribution_diagnostic" not in comparison.metadata:
        raise ValueError("PRF comparison must include distribution diagnostic metadata")
    if "map_at_k" not in comparison.delta:
        raise ValueError("PRF comparison must report MAP delta")


def validate_phase3_prf_service_integration() -> None:
    """Verify PRF integrates after Phase 1/2 in the refinement service."""
    from query_refinement.refinement_config import FULL_EXPANSION_ORDER

    retriever, profile, documents, idf_weights = _build_prf_corpus_stack()
    context = _synthetic_prf_context(
        profile=profile,
        documents=documents,
        feedback_documents=_pipeline_feedback_for_query(
            retriever, documents, profile, "retrieval query", top_k=3
        ),
        idf_weights=idf_weights,
    )
    refiner = create_query_refiner(
        RefinementConfig(
            enable_spell_correction=False,
            enable_synonym_expansion=True,
            enable_wordnet_expansion=False,
            enable_prf=True,
            synonym_source="static",
            enable_rewriting=False,
            lowercase=True,
            max_expansions=1,
            prf_top_k=3,
            prf_expansion_size=2,
            prf_min_term_frequency=1,
            prf_enabled_models=("tfidf",),
        )
    )
    query = Query(query_id="q_prf_stack", text="retrieval query")
    result = refiner.refine(query, context=context)
    step_names = [step.name for step in result.steps]

    if "synonym_expansion_static" in step_names and "prf_expansion" in step_names:
        if step_names.index("synonym_expansion_static") > step_names.index("prf_expansion"):
            raise ValueError("PRF must run after Phase 1 static expansion")

    if result.metadata.get("expansion_order") != list(FULL_EXPANSION_ORDER):
        raise ValueError("PRF-enabled refinement must expose FULL_EXPANSION_ORDER metadata")


def validate_phase3_prf_baseline_comparison() -> None:
    """Compare baseline vs PRF on a small controlled sample."""
    from pipeline.prf_diagnostics import compare_prf_against_baseline

    retriever, profile, documents, idf_weights = _build_prf_corpus_stack()
    from query_refinement.prf_context import PRFContext

    context = PRFContext(
        model_name="tfidf",
        documents=documents,
        text_profile=profile,
        idf_weights=idf_weights,
        retriever=retriever,
    )
    query = Query(query_id="q_prf_eval", text="retrieval feedback")
    qrels = {"q_prf_eval": {"d2": 1, "d1": 1}}

    comparison = compare_prf_against_baseline(
        query,
        prf_context=context,
        qrels=qrels,
        k=3,
        refinement_config=RefinementConfig(
            enable_spell_correction=False,
            enable_synonym_expansion=False,
            enable_wordnet_expansion=False,
            enable_prf=True,
            enable_rewriting=False,
            prf_top_k=3,
            prf_expansion_size=2,
            prf_min_term_frequency=1,
            prf_enabled_models=("tfidf",),
        ),
    )

    if comparison.baseline_query != query.text:
        raise ValueError("PRF comparison must preserve the baseline query text")
    if "precision_at_k" not in comparison.baseline_metrics:
        raise ValueError("PRF comparison must compute baseline metrics")
    if "ndcg_at_k" not in comparison.prf_metrics:
        raise ValueError("PRF comparison must compute PRF metrics")


def validate_prf_feedback_schema_retriever_agnostic() -> None:
    """Runtime + static checks: PRF feedback is retriever-neutral."""
    from dataclasses import fields
    from pathlib import Path

    from query_refinement.prf_context import PRFContext
    from query_refinement.prf_expander import PRFExpander
    from query_refinement.prf_feedback import FeedbackDocument
    from utils.schemas import Document, SearchResult

    expected_fields = {"doc_id", "content", "tokens", "score", "rank", "metadata"}
    actual_fields = {field.name for field in fields(FeedbackDocument)}
    if actual_fields != expected_fields:
        raise ValueError(
            f"FeedbackDocument must expose only neutral fields; got {actual_fields}"
        )

    retriever_specific_fields = {
        "model",
        "embedding",
        "vector",
        "vectors",
        "retriever",
        "inverted_index",
        "sparse_matrix",
    }
    if actual_fields & retriever_specific_fields:
        raise ValueError("FeedbackDocument must not expose retriever-specific fields")

    package_dir = Path(__file__).resolve().parent
    for path in sorted(package_dir.glob("prf*.py")):
        source = path.read_text(encoding="utf-8")
        if "from retrieval" in source or "import retrieval" in source:
            raise ValueError(f"{path.name} must not import retrieval modules")
        if "SearchResult" in source:
            raise ValueError(f"{path.name} must not reference SearchResult")

    retriever, profile, documents, idf_weights = _build_prf_corpus_stack()
    manual_feedback = [
        FeedbackDocument(
            doc_id="d2",
            content=documents["d2"].text,
            tokens=profile.process_document(documents["d2"].text),
            score=1.0,
            rank=1,
            metadata={"pass": "first"},
        )
    ]
    if isinstance(manual_feedback[0], SearchResult):
        raise ValueError("PRF feedback must not be SearchResult instances")

    context = PRFContext(
        model_name="tfidf",
        documents=documents,
        text_profile=profile,
        feedback_documents=manual_feedback,
        idf_weights=idf_weights,
        retriever=_ForbiddenSearchRetriever(),
    )
    config = RefinementConfig(
        enable_prf=True,
        enable_rewriting=False,
        prf_top_k=3,
        prf_expansion_size=2,
        prf_min_term_frequency=1,
        prf_enabled_models=("tfidf",),
    )
    result = PRFExpander(config).expand_text("retrieval feedback", context)
    if not isinstance(context.feedback_documents[0], FeedbackDocument):
        raise ValueError("PRF must consume FeedbackDocument feedback only")
    if result.metadata.get("prf_first_pass_doc_ids") != ["d2"]:
        raise ValueError("PRF must read doc_id from neutral feedback documents")


def _deterministic_mock_encode(texts: list[str]) -> Any:
    """Deterministic mock encoder for embedding expansion validation."""
    import numpy as np

    rows = []
    for text in texts:
        seed = sum(ord(char) * (index + 1) for index, char in enumerate(text)) % 10007
        row = np.array(
            [(seed * (dim + 3)) % 997 / 997.0 for dim in range(12)],
            dtype=float,
        )
        rows.append(row)
    return np.stack(rows)


def _build_embedding_validation_context() -> tuple[dict[str, Any], Any]:
    """Build a small corpus + embedding context for Phase 4 validation."""
    from query_refinement.embedding_adapter import build_embedding_expansion_context
    from utils.schemas import Document

    documents = {
        "d1": Document("d1", "information retrieval vector space model"),
        "d2": Document("d2", "query expansion pseudo relevance feedback"),
        "d3": Document("d3", "bm25 probabilistic ranking retrieval"),
        "d4": Document("d4", "semantic embedding nearest neighbor expansion"),
    }
    context = build_embedding_expansion_context(
        documents=documents,
        encode=_deterministic_mock_encode,
    )
    return documents, context


def validate_phase4_embedding_expansion() -> None:
    """Verify Phase 4 embedding expansion is semantic, bounded, and deterministic."""
    from query_refinement.embedding_expander import SemanticQueryExpander
    from query_refinement.refinement_config import FULL_EXPANSION_ORDER, PHASE4_EMBEDDING_EXPANSION
    from query_refinement.synonym_expansion import _STATIC_SYNONYMS

    _, context = _build_embedding_validation_context()
    config = RefinementConfig(
        enable_spell_correction=False,
        enable_synonym_expansion=False,
        enable_wordnet_expansion=False,
        enable_embedding_expansion=True,
        enable_prf=False,
        enable_rewriting=False,
        embedding_expansion_size=2,
        embedding_neighbor_pool=10,
        embedding_max_query_growth_ratio=1.5,
    )
    expander = SemanticQueryExpander(config)
    query_text = "retrieval feedback"

    first = expander.expand_text(query_text, context)
    second = expander.expand_text(query_text, context)
    if first.expanded_text != second.expanded_text:
        raise ValueError("Embedding expansion must be deterministic")

    if not _original_tokens_preserved(query_text, first.expanded_text):
        raise ValueError("Embedding expansion must preserve original query terms")

    if first.expanded_text != query_text and not first.expanded_text.startswith(query_text):
        raise ValueError("Embedding expansion must be append-only")

    appended = _count_appended_terms(query_text, first.expanded_text)
    if appended > config.embedding_expansion_size:
        raise ValueError("Embedding expansion must respect embedding_expansion_size")

    if first.metadata.get("strategy") != "embedding_semantic":
        raise ValueError("Embedding expansion must declare embedding_semantic strategy")

    if PHASE4_EMBEDDING_EXPANSION not in FULL_EXPANSION_ORDER:
        raise ValueError("FULL_EXPANSION_ORDER must include phase4_embedding")

    rankings = first.metadata.get("embedding_neighbor_rankings", [])
    if first.applied and not rankings:
        raise ValueError("Applied embedding expansion must expose neighbor rankings")

    if first.applied:
        for term in first.selected_terms:
            if term in _STATIC_SYNONYMS:
                pass  # allowed if also in semantic vocabulary
        if not first.selected_terms:
            raise ValueError("Applied embedding expansion must list selected semantic terms")

    no_context = expander.expand_text(query_text, None)
    if no_context.applied:
        raise ValueError("Embedding expansion must not run without context")
    if no_context.metadata.get("embedding_status") != "missing_context":
        raise ValueError("Missing context must set embedding_status=missing_context")

    if context.vocabulary_source != "corpus":
        raise ValueError("Validation context must use corpus-derived vocabulary")


def validate_embedding_vocabulary_from_corpus() -> None:
    """Verify expansion candidates are corpus tokens, not model vocabulary."""
    from query_refinement.embedding_adapter import extract_vocabulary_from_documents
    from utils.schemas import Document

    documents = {
        "d1": Document("d1", "unique corpus token xyzabc"),
        "d2": Document("d2", "another corpus token qwerty"),
    }
    vocab = extract_vocabulary_from_documents(documents)
    if not vocab:
        raise ValueError("Corpus vocabulary extraction must return terms")
    for term in vocab:
        if term not in " ".join(doc.text.lower() for doc in documents.values()):
            raise ValueError(f"Corpus vocabulary term must appear in documents: {term}")

    _, context = _build_embedding_validation_context()
    if context.vocabulary_source != "corpus":
        raise ValueError("Default embedding context must mark vocabulary_source=corpus")
    for term in context.vocabulary:
        corpus_text = " ".join(doc.text.lower() for doc in context.documents.values())
        if term not in corpus_text:
            raise ValueError(f"Expansion vocabulary term must come from corpus documents: {term}")


def validate_embedding_vocabulary_cache() -> None:
    """Verify corpus term embeddings are cached on the context (not recomputed each query)."""
    from query_refinement.embedding_expander import SemanticQueryExpander

    _, context = _build_embedding_validation_context()

    first = context.encode_vocabulary_terms()
    if context._cached_term_matrix is None:
        raise ValueError("encode_vocabulary_terms must populate the term matrix cache")

    second = context.encode_vocabulary_terms()
    if second is not first:
        raise ValueError("Repeated encode_vocabulary_terms must reuse cached matrix")

    config = RefinementConfig(
        enable_embedding_expansion=True,
        enable_rewriting=False,
        embedding_expansion_size=2,
        embedding_neighbor_pool=10,
    )
    expander = SemanticQueryExpander(config)
    expander.expand_text("retrieval feedback", context)
    expander.expand_text("retrieval feedback", context)
    if context._cached_term_matrix is None:
        raise ValueError("Expansion must leave vocabulary cache populated across queries")


def validate_embedding_similarity_floor() -> None:
    """Verify weak semantic neighbors are rejected via relative similarity floor."""
    from query_refinement.embedding_adapter import passes_semantic_similarity_floor
    from query_refinement.embedding_expander import SemanticQueryExpander

    if passes_semantic_similarity_floor(0.2, 1.0, min_relative_similarity=0.7):
        raise ValueError("Relative similarity floor must reject weak neighbors")
    if not passes_semantic_similarity_floor(0.75, 1.0, min_relative_similarity=0.7):
        raise ValueError("Relative similarity floor must accept strong neighbors")

    _, context = _build_embedding_validation_context()
    config = RefinementConfig(
        enable_embedding_expansion=True,
        enable_rewriting=False,
        embedding_expansion_size=3,
        embedding_neighbor_pool=10,
        embedding_min_relative_similarity=0.99,
    )
    strict = SemanticQueryExpander(config).expand_text("retrieval feedback", context)
    if strict.metadata.get("embedding_status") != "anti_drift_rejected":
        raise ValueError("Strict similarity floor must reject expansion when neighbors are weak")


def validate_embedding_before_prf_execution_order() -> None:
    """Verify Phase 4 embedding runs before Phase 3 PRF in the service stack."""
    from query_refinement.embedding_expander import EmbeddingQueryExpander
    from query_refinement.prf_expander import PRFQueryExpander
    from query_refinement.refinement_config import FULL_EXPANSION_ORDER
    from query_refinement.runtime_context import RefinementRuntimeContext
    from query_refinement.service import _build_expanders

    phase4_index = FULL_EXPANSION_ORDER.index("phase4_embedding")
    phase3_index = FULL_EXPANSION_ORDER.index("phase3_prf")
    if phase4_index >= phase3_index:
        raise ValueError("FULL_EXPANSION_ORDER must place phase4_embedding before phase3_prf")

    config = RefinementConfig(
        enable_spell_correction=False,
        enable_synonym_expansion=False,
        enable_wordnet_expansion=False,
        enable_embedding_expansion=True,
        enable_prf=True,
        enable_rewriting=False,
        embedding_expansion_size=2,
        embedding_neighbor_pool=10,
        prf_top_k=3,
        prf_expansion_size=2,
        prf_min_term_frequency=1,
        prf_enabled_models=("tfidf",),
    )
    expanders = _build_expanders(config)
    expander_types = [type(item).__name__ for item in expanders]
    emb_idx = expander_types.index("EmbeddingQueryExpander")
    prf_idx = expander_types.index("PRFQueryExpander")
    if emb_idx >= prf_idx:
        raise ValueError("_build_expanders must register embedding before PRF")

    retriever, profile, documents, idf_weights = _build_prf_corpus_stack()
    _, emb_context = _build_embedding_validation_context()
    prf_context = _synthetic_prf_context(
        profile=profile,
        documents=documents,
        feedback_documents=_pipeline_feedback_for_query(
            retriever, documents, profile, "retrieval feedback", top_k=3
        ),
        idf_weights=idf_weights,
    )
    refiner = create_query_refiner(config)
    query = Query(query_id="q_emb_prf", text="retrieval feedback")
    runtime = RefinementRuntimeContext(embedding=emb_context, prf=prf_context)
    result = refiner.refine(query, context=runtime)
    step_names = [step.name for step in result.steps]

    if "embedding_semantic_expansion" in step_names and "prf_expansion" in step_names:
        if step_names.index("embedding_semantic_expansion") > step_names.index("prf_expansion"):
            raise ValueError("Embedding expansion step must precede PRF expansion step")

    prf_steps = [step for step in result.steps if step.name == "prf_expansion"]
    if prf_steps and "embedding_semantic_expansion" in step_names:
        emb_steps = [step for step in result.steps if step.name == "embedding_semantic_expansion"]
        if emb_steps and prf_steps[0].before != emb_steps[0].after:
            raise ValueError("PRF must operate on the query after embedding expansion")


def validate_embedding_semantic_neighbor_selection() -> None:
    """Verify expansion ranks semantic neighbors (not static lexical synonyms)."""
    from query_refinement.embedding_adapter import rank_semantic_neighbors
    from query_refinement.embedding_expander import SemanticQueryExpander

    documents, context = _build_embedding_validation_context()
    config = RefinementConfig(
        enable_embedding_expansion=True,
        enable_rewriting=False,
        embedding_expansion_size=3,
        embedding_neighbor_pool=5,
    )
    query_text = "retrieval feedback"
    prepared_query = context.prepare_query(query_text)
    query_vector = context.encode([prepared_query])[0]
    term_matrix = context.encode_vocabulary_terms()
    ranked = rank_semantic_neighbors(
        query_vector,
        context.vocabulary,
        term_matrix,
        neighbor_pool=config.embedding_neighbor_pool,
    )
    if not ranked:
        raise ValueError("Semantic neighbor ranking must return candidates")

    if ranked != sorted(ranked, key=lambda item: (-item[1], item[0])):
        raise ValueError("Semantic neighbors must be deterministically ordered")

    result = SemanticQueryExpander(config).expand_text(query_text, context)
    if result.applied:
        for term in result.selected_terms:
            if term not in {item[0] for item in ranked}:
                raise ValueError("Selected terms must come from ranked semantic neighbors")


def validate_embedding_baseline_comparison() -> None:
    """Compare baseline vs embedding-expanded metrics on a small controlled sample."""
    from query_refinement.embedding_diagnostics import compare_embedding_expansion_against_baseline

    retriever, _, _, _ = _build_prf_corpus_stack()
    _, embedding_context = _build_embedding_validation_context()
  # use tfidf retriever for search execution only (outside expansion)
    query = Query(query_id="q_emb_eval", text="retrieval feedback")
    qrels = {"q_emb_eval": {"d2": 1, "d1": 1}}

    comparison = compare_embedding_expansion_against_baseline(
        query,
        search=lambda text, k: retriever.search(text, top_k=k),
        embedding_context=embedding_context,
        qrels=qrels,
        k=3,
        refinement_config=RefinementConfig(
            enable_spell_correction=False,
            enable_synonym_expansion=False,
            enable_wordnet_expansion=False,
            enable_embedding_expansion=True,
            enable_prf=False,
            enable_rewriting=False,
            embedding_neighbor_pool=10,
            embedding_expansion_size=2,
        ),
    )

    if comparison.baseline_query != query.text:
        raise ValueError("Embedding comparison must preserve baseline query text")
    if "precision_at_k" not in comparison.baseline_metrics:
        raise ValueError("Embedding comparison must compute baseline metrics")
    if "ndcg_at_k" not in comparison.expanded_metrics:
        raise ValueError("Embedding comparison must compute expanded metrics")


def validate_service_boundary() -> None:
    """Confirm QueryRefinementService orchestrates without retrieval dependencies."""
    service = QueryRefinementService()
    original = Query(query_id="q_svc", text="teh serach for informtion")
    result = service.refine(original)
    if not isinstance(result, ExpandedQuery):
        raise TypeError("Service must return ExpandedQuery")

    if result.original.text != original.text:
        raise ValueError("Service must preserve the original query text")

    repeat = service.refine(original)
    if repeat.query.text != result.query.text:
        raise ValueError("Service must be deterministic across repeated calls")


def validate_query_refinement() -> None:
    """Run all query refinement validation checks."""
    validate_phase0_interface()
    validate_phase1_rule_based_pipeline()
    validate_phase1_step_isolation()
    validate_synonym_append_only_strategy()
    validate_config_explicitness()
    validate_phase2_wordnet_expansion()
    validate_both_mode_expansion_order()
    validate_wordnet_token_cache()
    validate_phase2_stacked_modes()
    validate_phase4_embedding_expansion()
    validate_embedding_vocabulary_from_corpus()
    validate_embedding_vocabulary_cache()
    validate_embedding_similarity_floor()
    validate_embedding_before_prf_execution_order()
    validate_embedding_semantic_neighbor_selection()
    validate_embedding_baseline_comparison()
    validate_phase3_prf_expansion()
    validate_prf_transformer_only_no_retrieval()
    validate_prf_feedback_schema_retriever_agnostic()
    validate_prf_pipeline_second_pass()
    validate_prf_execution_order()
    validate_prf_rerun_ownership_unambiguous()
    validate_prf_embedding_support_explicit()
    validate_prf_alpha_and_anti_drift()
    validate_prf_pseudo_relevance_distribution()
    validate_prf_distribution_diagnostics()
    validate_phase3_prf_service_integration()
    validate_phase3_prf_baseline_comparison()
    validate_service_boundary()


def main() -> None:
    """Entry point for local query refinement diagnostics."""
    validate_query_refinement()
    print("Query refinement validation: PASS")


if __name__ == "__main__":
    main()
