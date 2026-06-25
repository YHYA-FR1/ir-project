"""Phase 1 static synonym expansion (append-only, deterministic)."""

from __future__ import annotations

import re

from query_refinement.base import SynonymExpander

# Maximum number of synonym terms that may be appended per expansion call.
DEFAULT_MAX_SYNONYM_EXPANSIONS = 2

# Curated static synonyms for IR/search terms. Keep small and conservative.
_STATIC_SYNONYMS: dict[str, list[str]] = {
    "search": ["retrieval", "lookup"],
    "document": ["doc", "record"],
    "query": ["question", "request"],
    "information": ["data", "knowledge"],
    "result": ["outcome", "answer"],
    "relevance": ["pertinence"],
    "embedding": ["vector", "representation"],
    "index": ["catalog"],
    "ranking": ["ordering", "scoring"],
}


def tokenize_query(text: str) -> list[str]:
    """Extract lowercase word tokens from query text in left-to-right order."""
    return re.findall(r"\w+(?:'\w+)?", text.lower())


def is_appendable_synonym(synonym: str, seen: set[str]) -> bool:
    """Return True when *synonym* may be appended without duplicating *seen* terms."""
    if not synonym or synonym in seen:
        return False
    if len(synonym) < 2:
        return False
    if len(synonym.split()) > 3:
        return False
    return True


def append_synonyms_deterministic(
    original_text: str,
    candidates: list[str],
    *,
    seen: set[str] | None = None,
    max_expansions: int = DEFAULT_MAX_SYNONYM_EXPANSIONS,
) -> str:
    """Append synonym terms after the original query text.

    Contract (Phase 1):
    - Original query text is never modified or overwritten.
    - Synonyms are appended only; original tokens are never removed or replaced.
    - Duplicate terms (original or previously appended) are skipped.
    - Candidate order is preserved; at most *max_expansions* new terms are added.
    - Output is stable across repeated calls with the same input.
    """
    if not original_text.strip() or max_expansions <= 0 or not candidates:
        return original_text

    known = set(seen) if seen is not None else set(tokenize_query(original_text))
    appended: list[str] = []

    for candidate in candidates:
        if len(appended) >= max_expansions:
            break
        synonym = candidate.lower()
        if not is_appendable_synonym(synonym, known):
            continue
        appended.append(synonym)
        known.add(synonym)

    if not appended:
        return original_text

    return f"{original_text} {' '.join(appended)}".strip()


class StaticSynonymExpander:
    """Append synonym terms from a curated in-code dictionary.

    Phase 1 uses only this expander. WordNet and other sources belong in later phases.
    """

    def __init__(self, synonyms: dict[str, list[str]] | None = None) -> None:
        self._synonyms = {
            key.lower(): [value.lower() for value in values]
            for key, values in (synonyms or _STATIC_SYNONYMS).items()
        }
        self.last_mode = "static"

    def expand(self, text: str, max_expansions: int = DEFAULT_MAX_SYNONYM_EXPANSIONS) -> str:
        """Append static synonym terms after the original query text."""
        self.last_mode = "static"
        if not text.strip() or max_expansions <= 0:
            return text

        tokens = tokenize_query(text)
        seen = set(tokens)
        candidates = self._collect_candidates(tokens)
        return append_synonyms_deterministic(
            text,
            candidates,
            seen=seen,
            max_expansions=max_expansions,
        )

    def _collect_candidates(self, tokens: list[str]) -> list[str]:
        """Collect synonym candidates in deterministic token-then-list order."""
        candidates: list[str] = []
        for token in tokens:
            for synonym in self._synonyms.get(token, []):
                candidates.append(synonym)
        return candidates


class PassthroughSynonymExpander:
    """No-op synonym expander for disabled refinement steps."""

    last_mode = "none"

    def expand(self, text: str, max_expansions: int = DEFAULT_MAX_SYNONYM_EXPANSIONS) -> str:
        return text


def _deprecated_level2_factory(*args: object, **kwargs: object) -> StaticSynonymExpander:
    import warnings

    warnings.warn(
        "Level2SynonymExpander is deprecated and maps to StaticSynonymExpander "
        "(Phase 1 only). For WordNet use wordnet_expander.WordNetQueryExpander (Phase 2).",
        DeprecationWarning,
        stacklevel=2,
    )
    return StaticSynonymExpander(*args, **kwargs)  # type: ignore[arg-type]


class _Level2SynonymExpanderDeprecated:
    """Deprecated shim — use StaticSynonymExpander or WordNetQueryExpander."""

    def __new__(cls, *args: object, **kwargs: object) -> StaticSynonymExpander:
        return _deprecated_level2_factory(*args, **kwargs)


Level2SynonymExpander = _Level2SynonymExpanderDeprecated
