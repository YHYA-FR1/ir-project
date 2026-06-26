"""Structured logging / trace payloads for multi-stage query refinement."""

from __future__ import annotations

from typing import Any

from query_refinement.base import ExpandedQuery
from query_refinement.refinement_config import RefinementConfig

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

_USER_FACING_STEP_LABELS = {
    "spell_correction": "Spell Correction",
    "wordnet_expansion": "WordNet Expansion",
    "embedding_semantic_expansion": "Embedding Expansion",
    "prf_expansion": "Pseudo-Relevance Feedback (PRF)",
}

_ORDERED_UI_STAGES: tuple[tuple[str, str, str], ...] = (
    ("spell_correction", "Spell Correction", "enable_spell_correction"),
    ("wordnet_expansion", "WordNet Expansion", "wordnet_expansion_enabled"),
    ("embedding_semantic_expansion", "Embedding Expansion", "embedding_expansion_enabled"),
    ("prf_expansion", "Pseudo-Relevance Feedback (PRF)", "prf_expansion_enabled"),
)


def _stage_enabled(refinement_config: RefinementConfig, flag_name: str) -> bool:
    attr = getattr(refinement_config, flag_name)
    if callable(attr):
        return bool(attr())
    return bool(attr)


def enrich_trace_expansion_stages(
    trace: dict[str, Any],
    refinement_config: RefinementConfig,
) -> dict[str, Any]:
    """Keep only enabled UI stages, in pipeline order."""
    step_by_name = {step["name"]: step for step in trace.get("steps", [])}
    stages: list[dict[str, Any]] = []
    current = trace.get("original", "")

    for step_id, label, flag_name in _ORDERED_UI_STAGES:
        if not _stage_enabled(refinement_config, flag_name):
            continue

        step = step_by_name.get(step_id)
        if step is not None:
            current = step.get("after") or current
            stages.append(
                {
                    "id": step_id,
                    "label": label,
                    "before": step.get("before", current),
                    "after": current,
                    "query": current,
                    "changed": step.get("before") != step.get("after"),
                }
            )
        else:
            stages.append(
                {
                    "id": step_id,
                    "label": label,
                    "before": current,
                    "after": current,
                    "query": current,
                    "changed": False,
                }
            )

    trace["expansion_stages"] = stages
    return trace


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
        "expansion_stages": [],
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
    lines = [f"  Original query           : {trace['original']}"]
    for stage in trace.get("expansion_stages", []):
        lines.append(f"  {stage['label']:<25}: {stage.get('query', stage.get('after', ''))}")
    lines.append(f"  Final search query       : {trace['final']}")
    return lines
