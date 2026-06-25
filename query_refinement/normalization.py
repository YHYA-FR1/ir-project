"""Text normalization for query refinement (Phase 1)."""

from __future__ import annotations

import re

from query_refinement.base import RefinementStep


def normalize_whitespace(text: str) -> str:
    """Collapse repeated whitespace while preserving single spaces."""
    return re.sub(r"\s+", " ", text).strip()


def apply_normalization(
    text: str,
    *,
    lowercase: bool = True,
) -> tuple[str, list[RefinementStep]]:
    """Standardize query text: whitespace cleanup and optional lowercasing.

    Returns the normalized text and a list of applied steps (empty when unchanged).
    """
    steps: list[RefinementStep] = []
    current = text

    normalized = normalize_whitespace(current)
    if normalized != current:
        steps.append(RefinementStep(name="normalize", before=current, after=normalized))
        current = normalized

    if lowercase:
        lowered = current.lower()
        if lowered != current:
            steps.append(RefinementStep(name="lowercase", before=current, after=lowered))
            current = lowered

    return current, steps
