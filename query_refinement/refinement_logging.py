"""Structured logging / trace payloads for multi-stage query refinement."""

from __future__ import annotations

from typing import Any

from query_refinement.base import ExpandedQuery

_RULE_STEPS = frozenset(
    {
        "normalize",
        "lowercase",
        "spell_correction",
        "synonym_expansion_static",
        "rewrite",
    }
)

_STAGE_STEP_TO_FIELD = {
    "wordnet_expansion": "after_wordnet",
    "embedding_semantic_expansion": "after_embedding",
    "prf_expansion": "after_prf",
}


def build_refinement_trace(
    original_text: str,
    *,
    pre_refined: ExpandedQuery | None = None,
    final_refined: ExpandedQuery | None = None,
) -> dict[str, Any]:
    """Build a stage-by-stage query trace for UI and runtime logs."""
    trace: dict[str, Any] = {
        "original": original_text,
        "after_rule_based": original_text,
        "after_wordnet": original_text,
        "after_embedding": original_text,
        "after_prf": original_text,
        "final": original_text,
        "steps": [],
    }

    source = final_refined or pre_refined
    if source is None:
        return trace

    current = original_text
    for step in source.steps:
        trace["steps"].append(
            {"name": step.name, "before": step.before, "after": step.after}
        )
        if not step.after:
            continue
        current = step.after
        if step.name in _RULE_STEPS:
            trace["after_rule_based"] = current
        field = _STAGE_STEP_TO_FIELD.get(step.name)
        if field is not None:
            trace[field] = current

    if trace["after_wordnet"] == original_text:
        trace["after_wordnet"] = trace["after_rule_based"]
    if trace["after_embedding"] == original_text:
        trace["after_embedding"] = trace["after_wordnet"]
    if trace["after_prf"] == original_text:
        trace["after_prf"] = trace["after_embedding"]

    trace["final"] = source.query.text
    return trace


def format_refinement_log_lines(trace: dict[str, Any]) -> list[str]:
    """Human-readable log lines for runtime / CLI output."""
    return [
        f"  Original query           : {trace['original']}",
        f"  After rule-based         : {trace['after_rule_based']}",
        f"  After WordNet expansion  : {trace['after_wordnet']}",
        f"  After embedding expansion: {trace['after_embedding']}",
        f"  After PRF expansion      : {trace['after_prf']}",
        f"  Final search query       : {trace['final']}",
    ]
