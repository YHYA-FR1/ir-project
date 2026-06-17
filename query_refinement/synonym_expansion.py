"""Synonym expansion with static fallback and optional WordNet support."""

from __future__ import annotations

import re

from query_refinement.base_refiner import SynonymExpander

# Deterministic fallback synonyms for common IR-related terms.
_STATIC_SYNONYMS: dict[str, list[str]] = {
    "search": ["retrieval", "lookup"],
    "document": ["doc", "record"],
    "query": ["question", "request"],
    "information": ["info", "data"],
    "relevance": ["pertinence"],
    "embedding": ["vector", "representation"],
    "index": ["catalog"],
    "ranking": ["ordering", "scoring"],
}


class StaticSynonymExpander:
    """Append a small number of synonym terms using a built-in dictionary."""

    def __init__(self, synonyms: dict[str, list[str]] | None = None) -> None:
        self._synonyms = {
            key.lower(): [value.lower() for value in values]
            for key, values in (synonyms or _STATIC_SYNONYMS).items()
        }

    def expand(self, text: str, max_expansions: int = 2) -> str:
        """Append synonym terms after the original query text."""
        if not text.strip() or max_expansions <= 0:
            return text

        tokens = re.findall(r"\w+(?:'\w+)?", text.lower())
        expansions: list[str] = []
        seen: set[str] = set(tokens)

        for token in tokens:
            for synonym in self._synonyms.get(token, []):
                if synonym in seen:
                    continue
                expansions.append(synonym)
                seen.add(synonym)
                if len(expansions) >= max_expansions:
                    break
            if len(expansions) >= max_expansions:
                break

        if not expansions:
            return text
        return f"{text} {' '.join(expansions)}".strip()


class WordNetSynonymExpander:
    """Optional WordNet-backed expander with safe fallback to static synonyms."""

    def __init__(self, fallback: SynonymExpander | None = None) -> None:
        self._fallback = fallback or StaticSynonymExpander()
        self._wordnet = None
        self._wordnet_available: bool | None = None

    def _ensure_wordnet(self) -> bool:
        if self._wordnet_available is not None:
            return self._wordnet_available
        try:
            from nltk.corpus import wordnet as wn  # type: ignore[import-untyped]

            self._wordnet = wn
            self._wordnet_available = True
        except Exception:
            self._wordnet_available = False
        return self._wordnet_available

    def expand(self, text: str, max_expansions: int = 2) -> str:
        """Expand using WordNet when available, otherwise use static fallback."""
        if not self._ensure_wordnet():
            return self._fallback.expand(text, max_expansions=max_expansions)

        assert self._wordnet is not None
        tokens = re.findall(r"\w+(?:'\w+)?", text.lower())
        expansions: list[str] = []
        seen: set[str] = set(tokens)

        for token in tokens:
            for synset in self._wordnet.synsets(token):
                for lemma in synset.lemmas():
                    synonym = lemma.name().replace("_", " ").lower()
                    if synonym == token or synonym in seen:
                        continue
                    expansions.append(synonym)
                    seen.add(synonym)
                    if len(expansions) >= max_expansions:
                        return f"{text} {' '.join(expansions)}".strip()
            if len(expansions) >= max_expansions:
                break

        if not expansions:
            return self._fallback.expand(text, max_expansions=max_expansions)
        return f"{text} {' '.join(expansions)}".strip()


class PassthroughSynonymExpander:
    """No-op synonym expander for disabled refinement steps."""

    def expand(self, text: str, max_expansions: int = 2) -> str:
        return text
