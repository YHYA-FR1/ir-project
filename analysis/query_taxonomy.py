"""Rule-based query classification for error analysis (no ML)."""

from __future__ import annotations

import re
from typing import Literal

QueryProfileTag = Literal[
    "short_query",
    "long_query",
    "named_entity_query",
    "ambiguous_query",
    "entity_heavy_query",
    "broad_query",
]

_TOKEN_PATTERN = re.compile(r"\w+(?:'\w+)?", re.UNICODE)
_AMBIGUOUS_TERMS = frozenset(
    {
        "what",
        "who",
        "where",
        "when",
        "why",
        "how",
        "which",
        "define",
        "explain",
        "describe",
        "information",
        "meaning",
    }
)


def tokenize_query_text(text: str) -> list[str]:
    return _TOKEN_PATTERN.findall(text.lower())


def classify_query_profile(query_text: str) -> tuple[str, ...]:
    """Assign deterministic text-only profile tags to a query."""
    tokens = tokenize_query_text(query_text)
    tags: list[str] = []

    if len(tokens) <= 3:
        tags.append("short_query")
    if len(tokens) >= 12:
        tags.append("long_query")

    capitalized = [
        word
        for word in re.findall(r"\b[A-Z][a-z]+\b", query_text)
        if word.lower() not in {"the", "a", "an"}
    ]
    if capitalized:
        tags.append("named_entity_query")
    if len(capitalized) >= 2:
        tags.append("entity_heavy_query")

    if len(tokens) <= 4 and set(tokens) <= _AMBIGUOUS_TERMS:
        tags.append("ambiguous_query")

    if len(tokens) >= 8 and len(set(tokens)) <= len(tokens) * 0.6:
        tags.append("broad_query")

    return tuple(sorted(set(tags)))
