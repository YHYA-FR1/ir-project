"""Document-weighted pseudo relevance distribution for PRF (transformer-only)."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Callable

from query_refinement.prf_adapter import WeightedFeedbackDoc

# Smoothing for length-normalized term frequency inside each feedback document.
_LENGTH_SMOOTHING = 1.0
# Conservative boost when a term is supported by multiple feedback documents.
_MULTI_DOC_SUPPORT_FACTOR = 0.05


@dataclass
class PRFTermEntry:
    """One candidate term in the pseudo relevance distribution."""

    term: str
    raw_score: float
    pseudo_relevance_prob: float
    document_support: int
    weighted_tf: float
    idf: float
    supporting_ranks: list[int] = field(default_factory=list)
    accepted: bool = False
    rejection_reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "term": self.term,
            "raw_score": round(self.raw_score, 6),
            "pseudo_relevance_prob": round(self.pseudo_relevance_prob, 6),
            "document_support": self.document_support,
            "weighted_tf": round(self.weighted_tf, 6),
            "idf": round(self.idf, 6),
            "supporting_ranks": list(self.supporting_ranks),
            "accepted": self.accepted,
            "rejection_reason": self.rejection_reason,
        }


@dataclass
class PRFDistributionModel:
    """Normalized pseudo relevance distribution over PRF candidate terms."""

    terms: list[PRFTermEntry]
    document_weights: list[dict[str, Any]]
    total_mass: float
    normalized: bool
    feedback_document_count: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "terms": [entry.to_dict() for entry in self.terms],
            "document_weights": list(self.document_weights),
            "total_mass": round(self.total_mass, 6),
            "normalized": self.normalized,
            "feedback_document_count": self.feedback_document_count,
        }

    def top_candidates(self, limit: int = 10) -> list[PRFTermEntry]:
        return self.terms[:limit]


def compute_document_weights(
    feedback: list[WeightedFeedbackDoc],
) -> list[dict[str, Any]]:
    """Compute normalized rank+score document weights (deterministic)."""
    if not feedback:
        return []

    positive_scores = [
        max(float(doc.score), 0.0) for doc in feedback if doc.score is not None
    ]
    score_sum = sum(positive_scores)
    has_scores = score_sum > 0.0

    raw_weights: list[tuple[WeightedFeedbackDoc, float]] = []
    for doc in feedback:
        rank_weight = 1.0 / max(doc.rank, 1)
        if has_scores and doc.score is not None:
            score_weight = max(float(doc.score), 0.0) / score_sum
        else:
            score_weight = 1.0 / len(feedback)
        raw_weights.append((doc, rank_weight * score_weight))

    total = sum(weight for _, weight in raw_weights) or 1.0
    breakdown: list[dict[str, Any]] = []
    for doc, combined in raw_weights:
        breakdown.append(
            {
                "doc_id": doc.doc_id,
                "rank": doc.rank,
                "score": doc.score,
                "rank_weight": round(1.0 / max(doc.rank, 1), 6),
                "normalized_weight": round(combined / total, 6),
            }
        )
    return breakdown


def _document_weight_map(breakdown: list[dict[str, Any]]) -> dict[str, float]:
    return {item["doc_id"]: float(item["normalized_weight"]) for item in breakdown}


def build_pseudo_relevance_distribution(
    query_tokens: list[str],
    feedback: list[WeightedFeedbackDoc],
    *,
    min_term_frequency: int,
    beta: float,
    idf_weights: dict[str, float] | None,
    is_valid_term: Callable[[str, set[str]], bool],
) -> PRFDistributionModel:
    """Build a smoothed, document-weighted pseudo relevance distribution."""
    query_set = set(query_tokens)
    doc_weight_breakdown = compute_document_weights(feedback)
    doc_weights = _document_weight_map(doc_weight_breakdown)

    doc_by_id = {doc.doc_id: doc for doc in feedback}
    raw_mass: dict[str, float] = {}
    weighted_tf: dict[str, float] = {}
    doc_support: dict[str, int] = {}
    supporting_ranks: dict[str, list[int]] = {}

    for doc_id, weight in sorted(doc_weights.items()):
        doc = doc_by_id.get(doc_id)
        if doc is None or not doc.tokens:
            continue

        local_tf: dict[str, int] = {}
        for token in doc.tokens:
            local_tf[token] = local_tf.get(token, 0) + 1

        doc_length = max(len(doc.tokens), 1)
        seen_in_doc: set[str] = set()

        for term, tf in sorted(local_tf.items()):
            if not is_valid_term(term, query_set):
                continue

            tf_norm = tf / (doc_length + _LENGTH_SMOOTHING)
            contribution = weight * tf_norm
            weighted_tf[term] = weighted_tf.get(term, 0.0) + contribution

            if term not in seen_in_doc:
                doc_support[term] = doc_support.get(term, 0) + 1
                supporting_ranks.setdefault(term, []).append(doc.rank)
                seen_in_doc.add(term)

    entries: list[PRFTermEntry] = []
    for term in sorted(weighted_tf.keys()):
        support = doc_support.get(term, 0)
        if support < min_term_frequency:
            continue

        idf = float(idf_weights.get(term, 1.0)) if idf_weights else 1.0
        support_multiplier = 1.0 + _MULTI_DOC_SUPPORT_FACTOR * max(support - 1, 0)
        raw = beta * weighted_tf[term] * idf * support_multiplier
        if raw <= 0.0:
            continue

        raw_mass[term] = raw
        entries.append(
            PRFTermEntry(
                term=term,
                raw_score=raw,
                pseudo_relevance_prob=0.0,
                document_support=support,
                weighted_tf=weighted_tf[term],
                idf=idf,
                supporting_ranks=sorted(supporting_ranks.get(term, [])),
            )
        )

    total_mass = sum(raw_mass.values())
    normalized = total_mass > 0.0
    if normalized:
        for entry in entries:
            entry.pseudo_relevance_prob = raw_mass[entry.term] / total_mass

    entries.sort(key=lambda item: (-item.raw_score, item.term))
    return PRFDistributionModel(
        terms=entries,
        document_weights=doc_weight_breakdown,
        total_mass=total_mass,
        normalized=normalized,
        feedback_document_count=len(feedback),
    )


def select_terms_from_distribution(
    distribution: PRFDistributionModel,
    *,
    expansion_size: int,
    alpha: float,
    min_idf: float,
    idf_weights: dict[str, float] | None,
    query_tokens: set[str],
    is_valid_term: Callable[[str, set[str]], bool],
) -> tuple[list[str], list[PRFTermEntry]]:
    """Select expansion terms from the pseudo relevance distribution."""
    if not distribution.terms or expansion_size <= 0 or not distribution.normalized:
        for entry in distribution.terms:
            entry.accepted = False
            entry.rejection_reason = "weak_distribution"
        return [], list(distribution.terms)

    top_score = distribution.terms[0].raw_score
    if top_score <= 0.0:
        for entry in distribution.terms:
            entry.rejection_reason = "zero_raw_score"
        return [], list(distribution.terms)

    min_score = top_score * alpha
    selected: list[str] = []
    ranking: list[PRFTermEntry] = []

    for entry in distribution.terms:
        if not is_valid_term(entry.term, query_tokens):
            entry.accepted = False
            entry.rejection_reason = "noise_or_duplicate"
            ranking.append(entry)
            continue
        if entry.raw_score < min_score:
            entry.accepted = False
            entry.rejection_reason = "below_alpha_threshold"
            ranking.append(entry)
            continue
        if idf_weights is not None and entry.idf < min_idf:
            entry.accepted = False
            entry.rejection_reason = "below_min_idf"
            ranking.append(entry)
            continue
        if len(selected) >= expansion_size:
            entry.accepted = False
            entry.rejection_reason = "expansion_size_reached"
            ranking.append(entry)
            continue

        entry.accepted = True
        entry.rejection_reason = None
        selected.append(entry.term)
        ranking.append(entry)

    return selected, ranking


def distribution_probabilities_sum_to_one(
    distribution: PRFDistributionModel,
    *,
    tolerance: float = 1e-6,
) -> bool:
    """Return True when normalized probabilities sum to ~1."""
    if not distribution.terms or not distribution.normalized:
        return not distribution.terms
    total = sum(entry.pseudo_relevance_prob for entry in distribution.terms)
    return math.isfinite(total) and abs(total - 1.0) <= tolerance
