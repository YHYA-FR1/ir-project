"""Tests for explicit PRF runtime mode resolution."""

from __future__ import annotations

from preprocessing.preprocessing_manager import create_preprocessing_manager
from runtime.prf_mode import (
    apply_prf_support_to_config,
    format_prf_skip_note,
    format_prf_status_line,
    refinement_config_for_runtime,
    refinement_config_from_defaults,
    resolve_prf_runtime_state,
    should_run_prf_orchestration,
)
from runtime.runtime_mode import RuntimeConfig


def test_prf_default_off() -> None:
    defaults = refinement_config_from_defaults()
    assert not defaults.prf_expansion_enabled()

    cfg = RuntimeConfig(mode="integrated")
    assert not cfg.enable_prf
    assert not refinement_config_for_runtime(cfg).prf_expansion_enabled()


def test_prf_runtime_toggle_on_for_tfidf() -> None:
    preprocessing = create_preprocessing_manager("integrated")
    cfg = RuntimeConfig(mode="integrated", enable_prf=True, model="tfidf")
    refinement = refinement_config_for_runtime(cfg)
    state = resolve_prf_runtime_state(refinement, "tfidf", preprocessing)

    assert state.pipeline_active
    assert state.config_enabled
    assert "active" in format_prf_status_line(state).lower()


def test_prf_unsupported_embedding_reported() -> None:
    preprocessing = create_preprocessing_manager("integrated")
    refinement = refinement_config_for_runtime(
        RuntimeConfig(mode="integrated", enable_prf=True)
    )
    state = resolve_prf_runtime_state(refinement, "embedding", preprocessing)

    assert not state.pipeline_active
    assert state.requested
    skip = format_prf_skip_note(state)
    assert skip is not None
    assert "embedding" in skip.lower()


def test_apply_prf_support_disables_unsupported_model() -> None:
    preprocessing = create_preprocessing_manager("integrated")
    refinement = refinement_config_for_runtime(
        RuntimeConfig(mode="integrated", enable_prf=True)
    )
    adjusted, state = apply_prf_support_to_config(
        refinement, "hybrid", preprocessing
    )
    assert not adjusted.prf_expansion_enabled()
    assert not state.pipeline_active
    assert not should_run_prf_orchestration(state, None)


def test_contract_validate_prf_runtime_mode() -> None:
    from utils.contract_validation import validate_prf_runtime_mode

    validate_prf_runtime_mode()
