"""Explicit PRF runtime mode: config resolution, model support, and pipeline gating.

PRF expansion is transformer-only (``query_refinement/prf_expander.py``).
Retrieval for feedback and optional second pass lives in ``pipeline/prf_orchestration.py``.
This module does not execute retrieval — it resolves whether the orchestration path runs.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import Any

import config
from preprocessing.preprocessing_manager import PreprocessingManager
from query_refinement.prf_adapter import (
    classify_prf_model_support,
    explicit_prf_disable_message,
)
from query_refinement.prf_context import PRFContext
from query_refinement.refinement_config import RefinementConfig
from runtime.runtime_mode import RuntimeConfig
from utils.schemas import Document


@dataclass(frozen=True)
class PRFRuntimeState:
    """Resolved PRF mode for one model + refinement configuration."""

    model_name: str
    requested: bool
    config_enabled: bool
    model_supported: bool
    pipeline_active: bool
    skip_reason: str | None
    user_message: str | None
    enabled_models: tuple[str, ...]

    def to_metadata(self) -> dict[str, Any]:
        return {
            "prf_requested": self.requested,
            "prf_config_enabled": self.config_enabled,
            "prf_model_supported": self.model_supported,
            "prf_pipeline_active": self.pipeline_active,
            "prf_skip_reason": self.skip_reason,
            "prf_user_message": self.user_message,
            "prf_enabled_models": list(self.enabled_models),
        }


def refinement_config_from_defaults(**overrides: Any) -> RefinementConfig:
    """Build ``RefinementConfig`` from ``config.QUERY_REFINEMENT`` with optional overrides."""
    defaults = getattr(config, "QUERY_REFINEMENT", {})
    base = RefinementConfig(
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
        prf_reject_without_improvement=defaults.get(
            "prf_reject_without_improvement", False
        ),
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
    if overrides:
        return replace(base, **overrides)
    return base


def refinement_config_for_runtime(cfg: RuntimeConfig) -> RefinementConfig:
    """Map ``RuntimeConfig`` refinement flags onto ``RefinementConfig``."""
    defaults = getattr(config, "QUERY_REFINEMENT", {})
    synonym_source = defaults.get("synonym_source", "static")
    if cfg.enable_wordnet_expansion and synonym_source == "static":
        synonym_source = "both" if defaults.get("enable_synonym_expansion", False) else "wordnet"

    return refinement_config_from_defaults(
        enable_wordnet_expansion=cfg.enable_wordnet_expansion,
        enable_embedding_expansion=cfg.enable_embedding_expansion,
        enable_prf=cfg.enable_prf,
        synonym_source=synonym_source,
        enable_synonym_expansion=defaults.get("enable_synonym_expansion", False)
        or cfg.enable_wordnet_expansion,
    )


def refinement_config_with_prf(
    enable_prf: bool,
    *,
    top_k: int | None = None,
    **overrides: Any,
) -> RefinementConfig:
    """Shared helper for benchmark/ablation-style toggles."""
    extra: dict[str, Any] = {"enable_prf": enable_prf, **overrides}
    if top_k is not None:
        extra["prf_top_k"] = top_k
    return refinement_config_from_defaults(**extra)


def assess_prf_support(
    *,
    model_name: str,
    refinement_config: RefinementConfig,
    preprocessing: PreprocessingManager,
) -> tuple[bool, str]:
    """Return whether PRF can run for *model_name* under the refinement config."""
    if not refinement_config.prf_expansion_enabled():
        return True, "prf_not_requested"
    supported, reason = classify_prf_model_support(
        model_name,
        enabled_models=refinement_config.prf_enabled_models,
        profile=preprocessing.lexical,
    )
    if supported:
        return True, "supported"
    return False, reason


def resolve_prf_runtime_state(
    refinement_config: RefinementConfig,
    model_name: str,
    preprocessing: PreprocessingManager,
) -> PRFRuntimeState:
    """Resolve explicit PRF mode without building context or running retrieval."""
    requested = bool(refinement_config.enable_prf)
    enabled_models = refinement_config.prf_enabled_models

    if not refinement_config.prf_expansion_enabled():
        return PRFRuntimeState(
            model_name=model_name,
            requested=requested,
            config_enabled=False,
            model_supported=True,
            pipeline_active=False,
            skip_reason="disabled_by_config",
            user_message=None,
            enabled_models=enabled_models,
        )

    supported, reason = classify_prf_model_support(
        model_name,
        enabled_models=enabled_models,
        profile=preprocessing.lexical,
    )
    if not supported:
        return PRFRuntimeState(
            model_name=model_name,
            requested=True,
            config_enabled=True,
            model_supported=False,
            pipeline_active=False,
            skip_reason=reason,
            user_message=explicit_prf_disable_message(model_name, reason),
            enabled_models=enabled_models,
        )

    return PRFRuntimeState(
        model_name=model_name,
        requested=True,
        config_enabled=True,
        model_supported=True,
        pipeline_active=True,
        skip_reason=None,
        user_message=None,
        enabled_models=enabled_models,
    )


def apply_prf_support_to_config(
    refinement_config: RefinementConfig,
    model_name: str,
    preprocessing: PreprocessingManager,
) -> tuple[RefinementConfig, PRFRuntimeState]:
    """Disable PRF in config when requested but unsupported; return resolved state."""
    state = resolve_prf_runtime_state(refinement_config, model_name, preprocessing)
    if state.config_enabled and not state.model_supported:
        return replace(refinement_config, enable_prf=False), state
    return refinement_config, state


def resolve_doc_text_from_map(doc_map: dict[str, Document]) -> Callable[[str], str]:
    """Resolve feedback document text from an in-memory map (top-k lookups only)."""

    def resolve(doc_id: str) -> str:
        doc = doc_map.get(doc_id)
        return doc.text if doc is not None else ""

    return resolve


def resolve_doc_text_from_resolver(resolver: Any) -> Callable[[str], str]:
    """Resolve feedback document text via ``DocumentResolutionLayer``."""

    def resolve(doc_id: str) -> str:
        doc = resolver.resolve(doc_id)
        return doc.text if doc is not None else ""

    return resolve


def build_prf_context_for_model(
    *,
    model_name: str,
    retriever: Any,
    preprocessing: PreprocessingManager,
    resolve_doc_text: Callable[[str], str] | None = None,
) -> PRFContext:
    """Build query-scoped PRF context (no corpus attachment at init time)."""
    return PRFContext(
        retriever=retriever,
        model_name=model_name,
        documents={},
        text_profile=preprocessing.lexical,
        resolve_doc_text=resolve_doc_text,
    )


def should_run_prf_orchestration(
    state: PRFRuntimeState,
    prf_context: PRFContext | None,
) -> bool:
    """True only when PRF is fully active and context is present."""
    return state.pipeline_active and prf_context is not None


def format_prf_status_line(state: PRFRuntimeState) -> str:
    """Single-line PRF status for runtime logs."""
    if state.pipeline_active:
        return (
            f"PRF: active (model={state.model_name!r}, "
            f"enabled_models={state.enabled_models})"
        )
    if not state.requested:
        return "PRF: inactive (disabled — enable_prf=False)"
    if state.skip_reason == "disabled_by_config":
        return "PRF: inactive (disabled in refinement config)"
    if not state.model_supported:
        detail = state.user_message or state.skip_reason or "unsupported model"
        return f"PRF: inactive — requested but skipped ({detail})"
    return "PRF: inactive"


def format_prf_skip_note(state: PRFRuntimeState) -> str | None:
    """Human-readable note when PRF was requested but will not run."""
    if state.pipeline_active or not state.requested:
        return None
    if state.skip_reason == "disabled_by_config":
        return None
    return state.user_message or f"PRF skipped: {state.skip_reason}"


def prf_state_from_refiner(
    query_refiner: Any,
    model_name: str,
    preprocessing: PreprocessingManager,
) -> PRFRuntimeState:
    """Resolve PRF state from an instantiated query refiner."""
    cfg = getattr(query_refiner, "config", None)
    if cfg is None:
        return resolve_prf_runtime_state(
            refinement_config_from_defaults(enable_prf=False),
            model_name,
            preprocessing,
        )
    return resolve_prf_runtime_state(cfg, model_name, preprocessing)
