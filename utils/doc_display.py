"""Human-readable labels for dataset document identifiers."""

from __future__ import annotations

import re

# Touché / args.me passage ids: {debate}-{timestamp}-{passage:05d}-000
_PASSAGE_ID_RE = re.compile(r"-(\d{5})-000$")


def passage_number(doc_id: str) -> int | None:
    """Extract the passage index from a Touché-style doc_id, if present."""
    match = _PASSAGE_ID_RE.search(str(doc_id))
    if not match:
        return None
    return int(match.group(1))


def display_doc_number(doc_id: str) -> str:
    """Short doc label for UI (e.g. ``Doc #3``)."""
    number = passage_number(doc_id)
    if number is not None:
        return f"Doc #{number}"
    return f"Doc {doc_id}"


def display_title(
    *,
    title: str | None,
    text: str | None,
    doc_id: str,
) -> str:
    """Prefer debate title, else a short text excerpt, else passage doc number."""
    if title and str(title).strip():
        return str(title).strip()
    if text and str(text).strip():
        excerpt = re.sub(r"\s+", " ", str(text)).strip()
        if len(excerpt) > 100:
            return f"{excerpt[:100]}..."
        return excerpt
    return display_doc_number(doc_id)
