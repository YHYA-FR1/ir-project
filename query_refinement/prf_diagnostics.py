"""Transformer-only PRF diagnostics (no retrieval execution)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from query_refinement.prf_adapter import (
    classify_prf_model_support,
    explicit_prf_disable_message,
    resolve_text_profile,
)
from query_refinement.prf_context import PRFContext
from query_refinement.prf_distribution import PRFDistributionModel
from query_refinement.refinement_config import RefinementConfig


@dataclass
class PRFModelSupportReport:
    """Whether PRF can run for a model/profile combination."""

    model_name: str
    supported: bool
    reason: str
    preprocessing_profile: str | None
    explicitly_disabled: bool = False
    user_message: str | None = None


@dataclass
class PRFDistributionDiagnostic:
    """Explainable PRF distribution and selection diagnostics."""

    applied: bool
    prf_status: str
    distribution_normalized: bool
    total_mass: float
    feedback_document_count: int
    document_weights: list[dict[str, Any]] = field(default_factory=list)
    top_candidates: list[dict[str, Any]] = field(default_factory=list)
    selected_terms: list[str] = field(default_factory=list)
    rejected_terms: list[dict[str, Any]] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "applied": self.applied,
            "prf_status": self.prf_status,
            "distribution_normalized": self.distribution_normalized,
            "total_mass": self.total_mass,
            "feedback_document_count": self.feedback_document_count,
            "document_weights": self.document_weights,
            "top_candidates": self.top_candidates,
            "selected_terms": self.selected_terms,
            "rejected_terms": self.rejected_terms,
            "notes": self.notes,
        }


def diagnose_prf_model_support(
    prf_context: PRFContext,
    *,
    enabled_models: tuple[str, ...] | None = None,
) -> PRFModelSupportReport:
    """Report whether PRF is supported from context data only (no search)."""
    enabled = enabled_models or RefinementConfig().prf_enabled_models
    profile = resolve_text_profile(prf_context)
    supported, reason = classify_prf_model_support(
        prf_context.model_name,
        enabled_models=enabled,
        profile=profile,
    )
    profile_name = getattr(profile, "profile_name", None) if profile else None
    user_message = None if supported else explicit_prf_disable_message(
        prf_context.model_name,
        reason,
    )
    return PRFModelSupportReport(
        model_name=prf_context.model_name,
        supported=supported,
        reason=reason,
        preprocessing_profile=profile_name,
        explicitly_disabled=not supported,
        user_message=user_message,
    )


def diagnose_prf_distribution_from_metadata(
    metadata: dict[str, Any],
    *,
    notes: list[str] | None = None,
) -> PRFDistributionDiagnostic:
    """Build a human-readable distribution diagnostic from PRF expansion metadata."""
    rankings = list(metadata.get("prf_term_rankings", []))
    selected = list(metadata.get("prf_selected_terms", []))
    rejected = [
        {
            "term": item.get("term"),
            "reason": item.get("rejection_reason"),
            "pseudo_relevance_prob": item.get("pseudo_relevance_prob"),
            "document_support": item.get("document_support"),
        }
        for item in rankings
        if not item.get("accepted")
    ]

    diagnostic_notes = list(notes or [])
    status = str(metadata.get("prf_status", "unknown"))
    if status == "anti_drift_rejected":
        diagnostic_notes.append(
            "Distribution produced no terms passing alpha/IDF/noise filters."
        )
    elif status == "applied":
        diagnostic_notes.append(
            f"Selected {len(selected)} terms from normalized pseudo relevance distribution."
        )

    return PRFDistributionDiagnostic(
        applied=status == "applied",
        prf_status=status,
        distribution_normalized=bool(metadata.get("prf_distribution_normalized")),
        total_mass=float(metadata.get("prf_distribution_total_mass", 0.0)),
        feedback_document_count=int(metadata.get("prf_first_pass_count", 0)),
        document_weights=list(metadata.get("prf_document_weights", [])),
        top_candidates=list(metadata.get("prf_term_distribution", [])),
        selected_terms=selected,
        rejected_terms=rejected,
        notes=diagnostic_notes,
    )


def diagnose_prf_distribution_model(
    distribution: PRFDistributionModel,
    *,
    selected_terms: list[str],
    prf_status: str,
) -> PRFDistributionDiagnostic:
    """Build diagnostics directly from a distribution model object."""
    rejected = [
        {
            "term": entry.term,
            "reason": entry.rejection_reason,
            "pseudo_relevance_prob": entry.pseudo_relevance_prob,
            "document_support": entry.document_support,
        }
        for entry in distribution.terms
        if not entry.accepted
    ]
    return PRFDistributionDiagnostic(
        applied=prf_status == "applied",
        prf_status=prf_status,
        distribution_normalized=distribution.normalized,
        total_mass=distribution.total_mass,
        feedback_document_count=distribution.feedback_document_count,
        document_weights=distribution.document_weights,
        top_candidates=[entry.to_dict() for entry in distribution.top_candidates(20)],
        selected_terms=list(selected_terms),
        rejected_terms=rejected,
    )
