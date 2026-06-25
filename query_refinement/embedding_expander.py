"""Phase 4 semantic (embedding) query expansion."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from query_refinement.base import BaseQueryExpander, ExpandedQuery, RefinementStep
from query_refinement.embedding_adapter import (
    is_valid_semantic_candidate,
    passes_semantic_similarity_floor,
    query_token_set,
    rank_semantic_neighbors,
)
from query_refinement.embedding_context import EmbeddingExpansionContext
from query_refinement.runtime_context import resolve_embedding_context
from query_refinement.refinement_config import RefinementConfig
from query_refinement.synonym_expansion import append_synonyms_deterministic, tokenize_query
from utils.schemas import Query

PHASE4_STRATEGY = "embedding_semantic"
EMBEDDING_EXECUTION_ORDER: tuple[str, ...] = (
    "encode_query",
    "rank_semantic_neighbors",
    "anti_drift_selection",
    "query_merge",
)


@dataclass
class EmbeddingExpansionResult:
    """Structured Phase 4 output (transformer-only, no retrieval)."""

    expanded_text: str
    selected_terms: list[str]
    neighbor_rankings: list[dict[str, Any]]
    notes: list[str]
    metadata: dict[str, Any]
    applied: bool
    original_text: str = ""

    @property
    def embedding_applied(self) -> bool:
        return self.applied


def _skipped_embedding_result(
    query_text: str,
    *,
    notes: list[str],
    metadata: dict[str, Any],
    reason: str,
) -> EmbeddingExpansionResult:
    metadata = {
        **metadata,
        "embedding_status": reason,
        "embedding_applied": False,
    }
    return EmbeddingExpansionResult(
        expanded_text=query_text,
        selected_terms=[],
        neighbor_rankings=[],
        notes=notes,
        metadata=metadata,
        applied=False,
        original_text=query_text,
    )


class SemanticQueryExpander:
    """Semantic expansion via embedding-space nearest neighbors (top-N ranking)."""

    def __init__(self, config: RefinementConfig) -> None:
        self.config = config

    def expand_text(
        self,
        query_text: str,
        context: EmbeddingExpansionContext | None,
    ) -> EmbeddingExpansionResult:
        notes: list[str] = []
        metadata: dict[str, Any] = {
            "strategy": PHASE4_STRATEGY,
            "embedding_execution_order": list(EMBEDDING_EXECUTION_ORDER),
            "embedding_neighbor_pool": self.config.embedding_neighbor_pool,
            "embedding_expansion_size": self.config.embedding_expansion_size,
            "embedding_min_relative_similarity": self.config.embedding_min_relative_similarity,
            "embedding_min_relative_similarity_role": "min_relative_score_vs_top_neighbor",
        }
        trace: list[str] = []

        if not query_text.strip():
            notes.append("empty query: embedding expansion skipped")
            return _skipped_embedding_result(
                query_text,
                notes=notes,
                metadata={**metadata, "embedding_status": "empty_query"},
                reason="empty_query",
            )

        if context is None:
            notes.append("embedding expansion skipped: no EmbeddingExpansionContext")
            return _skipped_embedding_result(
                query_text,
                notes=notes,
                metadata={**metadata, "embedding_status": "missing_context"},
                reason="missing_context",
            )

        if not context.vocabulary:
            notes.append("embedding expansion skipped: empty semantic vocabulary")
            return _skipped_embedding_result(
                query_text,
                notes=notes,
                metadata={**metadata, "embedding_status": "empty_vocabulary"},
                reason="empty_vocabulary",
            )

        metadata["embedding_vocabulary_source"] = context.vocabulary_source
        metadata["embedding_vocabulary_size"] = len(context.vocabulary)

        prepared_query = context.prepare_query(query_text)
        try:
            query_matrix = context.encode([prepared_query])
            term_matrix = context.encode_vocabulary_terms()
        except Exception as exc:
            notes.append(f"embedding expansion skipped: encoding failed ({exc})")
            return _skipped_embedding_result(
                query_text,
                notes=notes,
                metadata={**metadata, "embedding_status": "encoding_failed"},
                reason="encoding_failed",
            )

        trace.append("encode_query")
        query_vector = query_matrix[0]
        ranked_neighbors = rank_semantic_neighbors(
            query_vector,
            context.vocabulary,
            term_matrix,
            neighbor_pool=self.config.embedding_neighbor_pool,
        )
        trace.append("rank_semantic_neighbors")

        if not ranked_neighbors:
            notes.append("embedding expansion skipped: no semantic neighbors ranked")
            return _skipped_embedding_result(
                query_text,
                notes=notes,
                metadata={**metadata, "embedding_status": "no_neighbors", "embedding_execution_trace": trace},
                reason="no_neighbors",
            )

        query_tokens = query_token_set(query_text)
        selected: list[str] = []
        rankings_meta: list[dict[str, Any]] = []
        top_similarity = ranked_neighbors[0][1]
        similarity_floor = top_similarity * self.config.embedding_min_relative_similarity
        metadata["embedding_similarity_floor"] = round(similarity_floor, 6)

        for rank_index, (term, similarity) in enumerate(ranked_neighbors, start=1):
            accepted = (
                passes_semantic_similarity_floor(
                    similarity,
                    top_similarity,
                    min_relative_similarity=self.config.embedding_min_relative_similarity,
                )
                and is_valid_semantic_candidate(term, query_tokens)
            )
            rankings_meta.append(
                {
                    "term": term,
                    "similarity": round(similarity, 6),
                    "rank": rank_index,
                    "accepted": accepted,
                }
            )
            if not accepted:
                continue
            if len(selected) >= self.config.embedding_expansion_size:
                break
            selected.append(term)

        trace.append("anti_drift_selection")

        if not selected:
            notes.append(
                "embedding expansion skipped: anti-drift filters rejected all neighbors "
                f"(pool={self.config.embedding_neighbor_pool})"
            )
            return _skipped_embedding_result(
                query_text,
                notes=notes,
                metadata={
                    **metadata,
                    "embedding_status": "anti_drift_rejected",
                    "embedding_neighbor_rankings": rankings_meta,
                    "embedding_execution_trace": trace,
                },
                reason="anti_drift_rejected",
            )

        expanded = append_synonyms_deterministic(
            query_text,
            selected,
            seen=set(query_tokens),
            max_expansions=self.config.embedding_expansion_size,
        )
        trace.append("query_merge")

        original_token_count = len(tokenize_query(query_text))
        expanded_token_count = len(tokenize_query(expanded))
        growth_ratio = (
            expanded_token_count / original_token_count if original_token_count else 1.0
        )
        if growth_ratio > self.config.embedding_max_query_growth_ratio:
            notes.append(
                "embedding expansion skipped: exceeded embedding_max_query_growth_ratio "
                f"({growth_ratio:.2f} > {self.config.embedding_max_query_growth_ratio})"
            )
            if self.config.embedding_fallback_to_original:
                return _skipped_embedding_result(
                    query_text,
                    notes=notes,
                    metadata={
                        **metadata,
                        "embedding_status": "growth_limit_exceeded",
                        "embedding_growth_ratio": growth_ratio,
                        "embedding_neighbor_rankings": rankings_meta,
                        "embedding_execution_trace": trace,
                    },
                    reason="growth_limit_exceeded",
                )

        if expanded == query_text:
            notes.append("embedding expansion skipped: no terms appended after merge")
            return _skipped_embedding_result(
                query_text,
                notes=notes,
                metadata={
                    **metadata,
                    "embedding_status": "no_merge_change",
                    "embedding_neighbor_rankings": rankings_meta,
                    "embedding_execution_trace": trace,
                },
                reason="no_merge_change",
            )

        metadata.update(
            {
                "embedding_status": "applied",
                "embedding_applied": True,
                "embedding_selected_terms": selected,
                "embedding_neighbor_rankings": rankings_meta,
                "embedding_growth_ratio": growth_ratio,
                "embedding_execution_trace": trace,
            }
        )
        notes.append(
            "embedding semantic expansion applied "
            f"(pool={self.config.embedding_neighbor_pool}, size={len(selected)})"
        )
        notes.append(
            "top semantic neighbors: "
            + ", ".join(f"{item['term']}({item['similarity']:.3f})" for item in rankings_meta[:3])
        )

        return EmbeddingExpansionResult(
            expanded_text=expanded,
            selected_terms=selected,
            neighbor_rankings=rankings_meta,
            notes=notes,
            metadata=metadata,
            applied=True,
            original_text=query_text,
        )


class EmbeddingQueryExpander(BaseQueryExpander):
    """Phase 4 query expander wrapping SemanticQueryExpander."""

    def __init__(self, config: RefinementConfig) -> None:
        self.config = config
        self._expander = SemanticQueryExpander(config)

    def expand(self, query: Query, context: Any | None = None) -> ExpandedQuery:
        embedding_context = resolve_embedding_context(context)
        result = self._expander.expand_text(query.text, embedding_context)

        steps: list[RefinementStep] = []
        if result.applied and result.expanded_text != query.text:
            steps.append(
                RefinementStep(
                    name="embedding_semantic_expansion",
                    before=query.text,
                    after=result.expanded_text,
                )
            )

        return ExpandedQuery(
            original=query,
            query=Query(query_id=query.query_id, text=result.expanded_text),
            steps=steps,
            notes=result.notes,
            metadata=result.metadata,
        )
