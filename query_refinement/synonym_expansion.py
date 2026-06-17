"""Level-2 synonym expansion: static curated + optional WordNet."""

from __future__ import annotations

import re
import warnings
from typing import Literal

from query_refinement.base_refiner import SynonymExpander

SynonymSource = Literal["static", "wordnet", "both"]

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


def _tokenize(text: str) -> list[str]:
    return re.findall(r"\w+(?:'\w+)?", text.lower())


def _is_valid_synonym(synonym: str, token: str, seen: set[str]) -> bool:
    """Filter noisy or duplicate synonyms conservatively."""
    if not synonym or synonym == token or synonym in seen:
        return False
    if len(synonym) < 2:
        return False
    if len(synonym.split()) > 3:
        return False
    return True


def _append_synonyms(text: str, expansions: list[str]) -> str:
    if not expansions:
        return text
    return f"{text} {' '.join(expansions)}".strip()


class StaticSynonymExpander:
    """Append synonym terms from a curated in-code dictionary."""

    def __init__(self, synonyms: dict[str, list[str]] | None = None) -> None:
        self._synonyms = {
            key.lower(): [value.lower() for value in values]
            for key, values in (synonyms or _STATIC_SYNONYMS).items()
        }
        self.last_mode = "static"

    def expand(self, text: str, max_expansions: int = 2) -> str:
        """Append static synonym terms after the original query text."""
        self.last_mode = "static"
        if not text.strip() or max_expansions <= 0:
            return text

        tokens = _tokenize(text)
        seen: set[str] = set(tokens)
        expansions = self._collect_candidates(tokens, seen, max_expansions)
        return _append_synonyms(text, expansions)

    def _collect_candidates(
        self,
        tokens: list[str],
        seen: set[str],
        max_expansions: int,
    ) -> list[str]:
        expansions: list[str] = []
        for token in tokens:
            for synonym in self._synonyms.get(token, []):
                if not _is_valid_synonym(synonym, token, seen):
                    continue
                expansions.append(synonym)
                seen.add(synonym)
                if len(expansions) >= max_expansions:
                    return expansions
        return expansions


class WordNetSynonymExpander:
    """Optional WordNet expansion with deterministic ordering and safe fallback."""

    def __init__(self, fallback: SynonymExpander | None = None) -> None:
        self._fallback = fallback or StaticSynonymExpander()
        self._wordnet = None
        self._wordnet_available: bool | None = None
        self.last_mode = "wordnet"

    def expand(self, text: str, max_expansions: int = 2) -> str:
        """Expand using WordNet when available; otherwise fall back safely."""
        if not text.strip() or max_expansions <= 0:
            self.last_mode = "none"
            return text

        if not self._ensure_wordnet():
            self.last_mode = "static_fallback"
            warnings.warn(
                "WordNet unavailable; falling back to static synonym expansion.",
                stacklevel=2,
            )
            return self._fallback.expand(text, max_expansions=max_expansions)

        assert self._wordnet is not None
        tokens = _tokenize(text)
        seen: set[str] = set(tokens)
        expansions = self._collect_wordnet_candidates(tokens, seen, max_expansions)

        if not expansions:
            self.last_mode = "static_fallback"
            return self._fallback.expand(text, max_expansions=max_expansions)

        self.last_mode = "wordnet"
        return _append_synonyms(text, expansions)

    def _ensure_wordnet(self) -> bool:
        if self._wordnet_available is not None:
            return self._wordnet_available
        try:
            from nltk.corpus import wordnet as wn  # type: ignore[import-untyped]

            _ = wn.synsets("test")
            self._wordnet = wn
            self._wordnet_available = True
        except LookupError:
            try:
                import nltk  # type: ignore[import-untyped]

                nltk.download("wordnet", quiet=True)
                nltk.download("omw-1.4", quiet=True)
                from nltk.corpus import wordnet as wn  # type: ignore[import-untyped]

                _ = wn.synsets("test")
                self._wordnet = wn
                self._wordnet_available = True
            except Exception:
                self._wordnet_available = False
        except Exception:
            self._wordnet_available = False
        return self._wordnet_available

    def _collect_wordnet_candidates(
        self,
        tokens: list[str],
        seen: set[str],
        max_expansions: int,
    ) -> list[str]:
        assert self._wordnet is not None
        expansions: list[str] = []

        for token in tokens:
            synsets = sorted(self._wordnet.synsets(token), key=lambda synset: synset.name())
            for synset in synsets[:2]:
                lemmas = sorted(synset.lemmas(), key=lambda lemma: lemma.name())
                for lemma in lemmas[:3]:
                    synonym = lemma.name().replace("_", " ").lower()
                    if not _is_valid_synonym(synonym, token, seen):
                        continue
                    expansions.append(synonym)
                    seen.add(synonym)
                    if len(expansions) >= max_expansions:
                        return expansions
            if len(expansions) >= max_expansions:
                break
        return expansions


class Level2SynonymExpander:
    """Level-2 expander supporting static, WordNet, or both sources."""

    def __init__(self, source: SynonymSource = "static") -> None:
        self._source = source
        self._static = StaticSynonymExpander()
        self._wordnet = WordNetSynonymExpander(fallback=self._static)
        self.last_mode = "none"

    def expand(self, text: str, max_expansions: int = 2) -> str:
        """Expand using the configured synonym source."""
        if not text.strip() or max_expansions <= 0:
            self.last_mode = "none"
            return text

        if self._source == "static":
            result = self._static.expand(text, max_expansions=max_expansions)
            self.last_mode = self._static.last_mode
            return result

        if self._source == "wordnet":
            result = self._wordnet.expand(text, max_expansions=max_expansions)
            self.last_mode = self._wordnet.last_mode
            return result

        return self._expand_both(text, max_expansions=max_expansions)

    def _expand_both(self, text: str, max_expansions: int) -> str:
        tokens = _tokenize(text)
        seen: set[str] = set(tokens)
        expansions: list[str] = []
        wordnet_used = False

        for candidate in self._static._collect_candidates(tokens, seen, max_expansions):
            expansions.append(candidate)
            seen.add(candidate)
            if len(expansions) >= max_expansions:
                self.last_mode = "both_static"
                return _append_synonyms(text, expansions)

        if self._wordnet._ensure_wordnet():
            assert self._wordnet._wordnet is not None
            remaining = max_expansions - len(expansions)
            wordnet_candidates = self._wordnet._collect_wordnet_candidates(
                tokens,
                seen,
                remaining,
            )
            if wordnet_candidates:
                wordnet_used = True
            expansions.extend(wordnet_candidates)

        if expansions:
            self.last_mode = "both" if wordnet_used else "both_static"
            return _append_synonyms(text, expansions)

        self.last_mode = "static_fallback"
        return self._static.expand(text, max_expansions=max_expansions)


class PassthroughSynonymExpander:
    """No-op synonym expander for disabled refinement steps."""

    last_mode = "none"

    def expand(self, text: str, max_expansions: int = 2) -> str:
        return text
