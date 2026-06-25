"""Phase 3 Pseudo Relevance Feedback (PRF) query expansion."""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Any

from query_refinement.base import BaseQueryExpander, ExpandedQuery, RefinementStep
from query_refinement.prf_adapter import (
    classify_prf_model_support,
    collect_weighted_feedback_documents,
    explicit_prf_disable_message,
    resolve_text_profile,
)
from query_refinement.prf_context import PRFContext
from query_refinement.prf_distribution import (
    build_pseudo_relevance_distribution,
    select_terms_from_distribution,
)
from query_refinement.runtime_context import resolve_prf_context
from query_refinement.refinement_config import RefinementConfig
from query_refinement.synonym_expansion import append_synonyms_deterministic
from utils.schemas import Query

# PRF is transformer-only: analyzes pipeline-provided feedback, emits expansion plan.
PRF_EXECUTION_ORDER: tuple[str, ...] = (
    "feedback_token_extraction",
    "document_weighting",
    "pseudo_relevance_distribution",
    "anti_drift_selection",
    "query_merge",
    "rerun_plan_emitted",
)

PRF_ROLE = "transformer_only"
# Second-pass retrieval is executed only by the pipeline orchestrator.
PRF_SECOND_PASS_EXECUTOR = "pipeline_orchestrator"
PRF_RERUN_OWNER = PRF_SECOND_PASS_EXECUTOR  # backward-compatible alias

PRF_NOISE_TERMS: frozenset[str] = frozenset(
    {
        "thing",
        "things",
        "object",
        "objects",
        "entity",
        "entities",
        "document",
        "documents",
        "text",
        "word",
        "words",
        "information",
        "data",
        "item",
        "items",
        "content",
        "result",
        "results",
        "model",
        "system",
        "method",
        "approach",
        "use",
        "used",
        "using",
    }
)


def is_valid_prf_term(term: str, query_tokens: set[str]) -> bool:
    if not term or term in query_tokens:
        return False
    if len(term) < 2:
        return False
    if term in PRF_NOISE_TERMS:
        return False
    return True


def score_feedback_terms(
    query_tokens: list[str],
    feedback_docs: list[tuple[int, list[str]]],
    *,
    min_term_frequency: int,
    beta: float,
    idf_weights: dict[str, float] | None,
) -> list[tuple[str, float]]:
    """Score PRF candidate terms (backward-compatible wrapper over distribution model)."""
    from query_refinement.prf_adapter import WeightedFeedbackDoc

    weighted = [
        WeightedFeedbackDoc(doc_id=f"doc_{rank}", rank=rank, score=None, tokens=tokens)
        for rank, tokens in feedback_docs
    ]
    distribution = build_pseudo_relevance_distribution(
        query_tokens,
        weighted,
        min_term_frequency=min_term_frequency,
        beta=beta,
        idf_weights=idf_weights,
        is_valid_term=is_valid_prf_term,
    )
    return [(entry.term, entry.raw_score) for entry in distribution.terms]


def select_prf_terms(
    scored_terms: list[tuple[str, float]],
    *,
    expansion_size: int,
    alpha: float,
    min_idf: float,
    idf_weights: dict[str, float] | None,
) -> list[str]:
    """Select expansion terms using alpha relative-score and IDF anti-drift filters."""
    if not scored_terms or expansion_size <= 0:
        return []

    top_score = scored_terms[0][1]
    if top_score <= 0.0:
        return []

    min_score = top_score * alpha
    selected: list[str] = []

    for term, score in scored_terms:
        if len(selected) >= expansion_size:
            break
        if score < min_score:
            continue
        if idf_weights is not None and idf_weights.get(term, 0.0) < min_idf:
            continue
        selected.append(term)

    return selected


@dataclass
class PRFExpansionResult:
    """Structured PRF output: data and signals only (no retrieval execution)."""

    expanded_text: str
    selected_terms: list[str]
    notes: list[str]
    metadata: dict[str, Any]
    applied: bool
    should_rerun_search: bool = False
    prf_rerun_reason: str | None = None
    original_text: str = ""

    @property
    def prf_applied(self) -> bool:
        return self.applied

    @property
    def requires_second_search(self) -> bool:
        """Alias for pipeline orchestrators (backward-compatible signal name)."""
        return self.should_rerun_search


def _skipped_prf_result(
    query_text: str,
    *,
    notes: list[str],
    metadata: dict[str, Any],
    prf_rerun_reason: str,
) -> PRFExpansionResult:
    metadata = {
        **metadata,
        "should_rerun_search": False,
        "requires_second_search": False,
        "prf_rerun_reason": prf_rerun_reason,
        "prf_role": PRF_ROLE,
        "prf_second_pass_executor": PRF_SECOND_PASS_EXECUTOR,
        "prf_rerun_owner": PRF_RERUN_OWNER,
        "prf_applied": False,
    }
    return PRFExpansionResult(
        expanded_text=query_text,
        selected_terms=[],
        notes=notes,
        metadata=metadata,
        applied=False,
        should_rerun_search=False,
        prf_rerun_reason=prf_rerun_reason,
        original_text=query_text,
    )


class PRFExpander:
    """Transformer-only PRF expansion from pipeline-provided feedback documents.

    PRF analyzes ``PRFContext.feedback_documents`` and returns an expansion plan.
    It does not call ``retriever.search``; the pipeline orchestrator runs all
    retrieval passes.
    """

    def __init__(self, config: RefinementConfig) -> None:
        self.config = config

    def expand_text(
        self,
        query_text: str,
        context: PRFContext | None,
    ) -> PRFExpansionResult:
        notes: list[str] = []
        metadata: dict[str, Any] = {
            "strategy": "prf_pseudo_relevance_distribution",
            "prf_role": PRF_ROLE,
            "prf_alpha_role": "min_relative_score_vs_top_term",
            "prf_beta_role": "distribution_mass_multiplier",
            "prf_alpha": self.config.prf_alpha,
            "prf_beta": self.config.prf_beta,
            "prf_execution_order": list(PRF_EXECUTION_ORDER),
            "prf_second_pass_executor": PRF_SECOND_PASS_EXECUTOR,
            "prf_rerun_owner": PRF_RERUN_OWNER,
        }
        execution_trace: list[str] = []

        if self.config.prf_rerun_search:
            warnings.warn(
                "prf_rerun_search is deprecated and ignored; the pipeline "
                "orchestrator executes second-pass retrieval when "
                "requires_second_search=True.",
                UserWarning,
                stacklevel=2,
            )

        if not query_text.strip():
            notes.append("empty query: PRF skipped")
            return _skipped_prf_result(
                query_text,
                notes=notes,
                metadata={**metadata, "prf_status": "empty_query"},
                prf_rerun_reason="empty_query",
            )

        if context is None:
            notes.append("PRF skipped: no PRFContext provided")
            return _skipped_prf_result(
                query_text,
                notes=notes,
                metadata={**metadata, "prf_status": "missing_context"},
                prf_rerun_reason="missing_context",
            )

        profile = resolve_text_profile(context)
        supported, support_reason = classify_prf_model_support(
            context.model_name,
            enabled_models=self.config.prf_enabled_models,
            profile=profile,
        )
        if not supported:
            disable_message = explicit_prf_disable_message(
                context.model_name,
                support_reason,
            )
            if disable_message:
                warnings.warn(disable_message, UserWarning, stacklevel=2)
                notes.append(disable_message)
            else:
                notes.append(
                    f"PRF skipped: {support_reason} (model={context.model_name!r})"
                )
            status = (
                "disabled_embedding_lexical_only"
                if context.model_name == "embedding"
                else (
                    "disabled_hybrid_lexical_only"
                    if context.model_name == "hybrid"
                    else support_reason
                )
            )
            return _skipped_prf_result(
                query_text,
                notes=notes,
                metadata={
                    **metadata,
                    "prf_status": status,
                    "prf_model_supported": False,
                    "prf_explicitly_disabled": True,
                    "prf_fallback": False,
                },
                prf_rerun_reason=status,
            )

        metadata["prf_model_supported"] = True
        metadata["prf_explicitly_disabled"] = False
        assert profile is not None

        feedback_results = context.feedback_documents
        if feedback_results is None:
            notes.append(
                "PRF skipped: missing feedback_documents (pipeline must run first retrieval)"
            )
            return _skipped_prf_result(
                query_text,
                notes=notes,
                metadata={**metadata, "prf_status": "missing_feedback_results"},
                prf_rerun_reason="missing_feedback_results",
            )

        metadata["prf_first_pass_completed"] = True
        metadata["prf_first_pass_doc_ids"] = [doc.doc_id for doc in feedback_results]
        metadata["prf_first_pass_count"] = len(feedback_results)
        metadata["prf_first_pass_source"] = "pipeline_orchestrator"

        if not feedback_results:
            notes.append("PRF skipped: no feedback documents in pipeline results")
            return _skipped_prf_result(
                query_text,
                notes=notes,
                metadata={**metadata, "prf_status": "no_feedback_docs"},
                prf_rerun_reason="no_feedback_docs",
            )

        weighted_feedback = collect_weighted_feedback_documents(
            feedback_results,
            documents=context.documents,
            profile=profile,
        )
        execution_trace.append("feedback_token_extraction")

        if not weighted_feedback:
            notes.append("PRF skipped: feedback documents have no usable tokens")
            return _skipped_prf_result(
                query_text,
                notes=notes,
                metadata={**metadata, "prf_status": "no_feedback_tokens", "prf_execution_trace": execution_trace},
                prf_rerun_reason="no_feedback_tokens",
            )

        execution_trace.append("document_weighting")

        query_tokens = profile.process_query(query_text)
        if not query_tokens:
            notes.append("PRF skipped: query produced no tokens after preprocessing")
            return _skipped_prf_result(
                query_text,
                notes=notes,
                metadata={**metadata, "prf_status": "empty_query_tokens", "prf_execution_trace": execution_trace},
                prf_rerun_reason="empty_query_tokens",
            )

        idf_weights = context.idf_weights
        distribution = build_pseudo_relevance_distribution(
            query_tokens,
            weighted_feedback,
            min_term_frequency=self.config.prf_min_term_frequency,
            beta=self.config.prf_beta,
            idf_weights=idf_weights,
            is_valid_term=is_valid_prf_term,
        )
        execution_trace.append("pseudo_relevance_distribution")
        metadata["prf_document_weights"] = distribution.document_weights
        metadata["prf_distribution_normalized"] = distribution.normalized
        metadata["prf_distribution_total_mass"] = distribution.total_mass

        selected, ranking = select_terms_from_distribution(
            distribution,
            expansion_size=self.config.prf_expansion_size,
            alpha=self.config.prf_alpha,
            min_idf=self.config.prf_min_idf,
            idf_weights=idf_weights,
            query_tokens=set(query_tokens),
            is_valid_term=is_valid_prf_term,
        )
        metadata["prf_term_rankings"] = [entry.to_dict() for entry in ranking]
        metadata["prf_term_distribution"] = [
            entry.to_dict() for entry in distribution.top_candidates(20)
        ]
        execution_trace.append("anti_drift_selection")

        if not selected:
            notes.append(
                "PRF skipped: anti-drift filters rejected all candidates "
                f"(alpha={self.config.prf_alpha}, min_idf={self.config.prf_min_idf})"
            )
            return _skipped_prf_result(
                query_text,
                notes=notes,
                metadata={**metadata, "prf_status": "anti_drift_rejected", "prf_execution_trace": execution_trace},
                prf_rerun_reason="anti_drift_rejected",
            )

        expanded = append_synonyms_deterministic(
            query_text,
            selected,
            seen=set(query_tokens),
            max_expansions=self.config.prf_expansion_size,
        )
        execution_trace.append("query_merge")

        original_token_count = len(query_tokens)
        expanded_token_count = len(profile.process_query(expanded))
        growth_ratio = (
            expanded_token_count / original_token_count if original_token_count else 1.0
        )
        if growth_ratio > self.config.prf_max_query_growth_ratio:
            notes.append(
                "PRF skipped: expansion exceeded prf_max_query_growth_ratio "
                f"({growth_ratio:.2f} > {self.config.prf_max_query_growth_ratio})"
            )
            if self.config.prf_fallback_to_original:
                return _skipped_prf_result(
                    query_text,
                    notes=notes,
                    metadata={
                        **metadata,
                        "prf_status": "growth_limit_exceeded",
                        "prf_growth_ratio": growth_ratio,
                        "prf_execution_trace": execution_trace,
                    },
                    prf_rerun_reason="growth_limit_exceeded",
                )

        if expanded == query_text:
            notes.append("PRF skipped: no terms appended after merge")
            return _skipped_prf_result(
                query_text,
                notes=notes,
                metadata={**metadata, "prf_status": "no_merge_change", "prf_execution_trace": execution_trace},
                prf_rerun_reason="no_merge_change",
            )

        execution_trace.append("rerun_plan_emitted")
        rerun_reason = "expansion_applied_rerun_with_expanded_query"
        metadata.update(
            {
                "prf_status": "applied",
                "prf_applied": True,
                "prf_top_k": self.config.prf_top_k,
                "prf_feedback_docs": len(weighted_feedback),
                "prf_selected_terms": selected,
                "prf_selected_term_scores": {
                    entry.term: round(entry.raw_score, 6)
                    for entry in ranking
                    if entry.accepted
                },
                "prf_growth_ratio": growth_ratio,
                "preprocessing_profile": profile.profile_name,
                "should_rerun_search": True,
                "requires_second_search": True,
                "prf_rerun_reason": rerun_reason,
                "prf_execution_trace": execution_trace,
                "prf_fallback": False,
            }
        )
        notes.append(
            "PRF expansion applied "
            f"(top_k={self.config.prf_top_k}, size={len(selected)}, "
            f"alpha={self.config.prf_alpha}, beta={self.config.prf_beta})"
        )
        notes.append(
            "PRF proposes second-pass retrieval (requires_second_search=True); "
            "pipeline orchestrator must execute search"
        )

        return PRFExpansionResult(
            expanded_text=expanded,
            selected_terms=selected,
            notes=notes,
            metadata=metadata,
            applied=True,
            should_rerun_search=True,
            prf_rerun_reason=rerun_reason,
            original_text=query_text,
        )


class PRFQueryExpander(BaseQueryExpander):
    """Phase 3 query expander wrapping PRFExpander."""

    def __init__(self, config: RefinementConfig) -> None:
        self.config = config
        self._expander = PRFExpander(config)

    def expand(self, query: Query, context: Any | None = None) -> ExpandedQuery:
        prf_context = resolve_prf_context(context)
        result = self._expander.expand_text(query.text, prf_context)

        steps: list[RefinementStep] = []
        if result.applied and result.expanded_text != query.text:
            steps.append(
                RefinementStep(
                    name="prf_expansion",
                    before=query.text,
                    after=result.expanded_text,
                )
            )

        return ExpandedQuery(
            original=query,
            query=Query(query_id=query.query_id, text=result.expanded_text),
            steps=steps,
            notes=result.notes,
            metadata={
                **result.metadata,
                "should_rerun_search": result.should_rerun_search,
                "requires_second_search": result.requires_second_search,
                "prf_rerun_reason": result.prf_rerun_reason,
            },
        )
