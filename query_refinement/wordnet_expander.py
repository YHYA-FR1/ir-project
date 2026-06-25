"""Phase 2 WordNet lexical expansion (synonyms → hypernyms → hyponyms)."""

from __future__ import annotations

from typing import Any, Protocol, runtime_checkable

from query_refinement.base import BaseQueryExpander, ExpandedQuery, RefinementStep
from query_refinement.refinement_config import RefinementConfig
from query_refinement.synonym_expansion import (
    append_synonyms_deterministic,
    is_appendable_synonym,
    tokenize_query,
)
from utils.schemas import Query

# Overly broad WordNet lemmas that add noise without improving retrieval.
GENERIC_WORDNET_TERMS: frozenset[str] = frozenset(
    {
        "thing",
        "things",
        "object",
        "objects",
        "entity",
        "entities",
        "vehicle",
        "vehicles",
        "abstraction",
        "whole",
        "part",
        "portion",
        "area",
        "region",
        "communication",
        "measure",
        "unit",
        "group",
        "person",
        "matter",
        "substance",
        "attribute",
        "physical entity",
        "psychological feature",
        "cognition",
        "act",
        "activity",
    }
)


@runtime_checkable
class _WordNetCorpus(Protocol):
    def synsets(self, name: str) -> list[Any]:
        ...


def _lemma_name(lemma: Any) -> str:
    return lemma.name().replace("_", " ").lower()


def is_valid_wordnet_candidate(term: str, token: str, seen: set[str]) -> bool:
    """Filter WordNet candidates conservatively for search-safe expansion."""
    if not is_appendable_synonym(term, seen):
        return False
    if term == token:
        return False
    if term in GENERIC_WORDNET_TERMS:
        return False
    if any(generic in term.split() for generic in GENERIC_WORDNET_TERMS):
        return False
    return True


class WordNetResource:
    """Lazy, shared WordNet loader with safe unavailable handling."""

    _wn: _WordNetCorpus | None = None
    _available: bool | None = None

    @classmethod
    def get(cls) -> _WordNetCorpus | None:
        if cls._available is False:
            return None
        if cls._wn is not None:
            return cls._wn

        try:
            from nltk.corpus import wordnet as wn  # type: ignore[import-untyped]

            _ = wn.synsets("test")
            cls._wn = wn
            cls._available = True
        except LookupError:
            try:
                import nltk  # type: ignore[import-untyped]

                nltk.download("wordnet", quiet=True)
                nltk.download("omw-1.4", quiet=True)
                from nltk.corpus import wordnet as wn  # type: ignore[import-untyped]

                _ = wn.synsets("test")
                cls._wn = wn
                cls._available = True
            except Exception:
                cls._available = False
                cls._wn = None
        except Exception:
            cls._available = False
            cls._wn = None

        return cls._wn

    @classmethod
    def is_available(cls) -> bool:
        return cls.get() is not None

    @classmethod
    def reset_for_tests(cls) -> None:
        """Reset cached availability (validation/tests only)."""
        cls._wn = None
        cls._available = None


def _sorted_synsets(wn: _WordNetCorpus, token: str) -> list[Any]:
    return sorted(wn.synsets(token), key=lambda synset: synset.name())


def _synonym_candidates(wn: _WordNetCorpus, token: str) -> list[str]:
    candidates: list[str] = []
    for synset in _sorted_synsets(wn, token)[:2]:
        for lemma in sorted(synset.lemmas(), key=lambda item: item.name())[:3]:
            candidates.append(_lemma_name(lemma))
    return candidates


def _hypernym_candidates(wn: _WordNetCorpus, token: str) -> list[str]:
    candidates: list[str] = []
    for synset in _sorted_synsets(wn, token)[:2]:
        for hypernym in sorted(synset.hypernyms(), key=lambda item: item.name())[:2]:
            for lemma in sorted(hypernym.lemmas(), key=lambda item: item.name())[:2]:
                candidates.append(_lemma_name(lemma))
    return candidates


def _hyponym_candidates(wn: _WordNetCorpus, token: str) -> list[str]:
    candidates: list[str] = []
    for synset in _sorted_synsets(wn, token)[:2]:
        for hyponym in sorted(synset.hyponyms(), key=lambda item: item.name())[:2]:
            for lemma in sorted(hyponym.lemmas(), key=lambda item: item.name())[:2]:
                candidates.append(_lemma_name(lemma))
    return candidates


class WordNetTokenCache:
    """Per-expander cache for deterministic WordNet lemma lookups by token."""

    def __init__(self) -> None:
        self._synonyms: dict[str, tuple[str, ...]] = {}
        self._hypernyms: dict[str, tuple[str, ...]] = {}
        self._hyponyms: dict[str, tuple[str, ...]] = {}
        self.hits: int = 0
        self.misses: int = 0

    @staticmethod
    def _normalize_token(token: str) -> str:
        return token.lower()

    def synonyms_for(self, wn: _WordNetCorpus, token: str) -> tuple[str, ...]:
        key = self._normalize_token(token)
        if key in self._synonyms:
            self.hits += 1
            return self._synonyms[key]
        self.misses += 1
        values = tuple(_synonym_candidates(wn, key))
        self._synonyms[key] = values
        return values

    def hypernyms_for(self, wn: _WordNetCorpus, token: str) -> tuple[str, ...]:
        key = self._normalize_token(token)
        if key in self._hypernyms:
            self.hits += 1
            return self._hypernyms[key]
        self.misses += 1
        values = tuple(_hypernym_candidates(wn, key))
        self._hypernyms[key] = values
        return values

    def hyponyms_for(self, wn: _WordNetCorpus, token: str) -> tuple[str, ...]:
        key = self._normalize_token(token)
        if key in self._hyponyms:
            self.hits += 1
            return self._hyponyms[key]
        self.misses += 1
        values = tuple(_hyponym_candidates(wn, key))
        self._hyponyms[key] = values
        return values

    def stats(self) -> dict[str, int]:
        """Return cache hit/miss counters for diagnostics."""
        return {
            "hits": self.hits,
            "misses": self.misses,
            "synonym_tokens": len(self._synonyms),
            "hypernym_tokens": len(self._hypernyms),
            "hyponym_tokens": len(self._hyponyms),
        }


def collect_wordnet_candidates(
    wn: _WordNetCorpus,
    tokens: list[str],
    *,
    seen: set[str],
    max_expansions: int,
    max_per_token: int,
    cache: WordNetTokenCache | None = None,
) -> list[str]:
    """Collect candidates in order: synonyms → hypernyms → hyponyms."""
    if max_expansions <= 0 or max_per_token <= 0:
        return []

    if cache is not None:
        collectors = (
            lambda _wn, token: list(cache.synonyms_for(_wn, token)),
            lambda _wn, token: list(cache.hypernyms_for(_wn, token)),
            lambda _wn, token: list(cache.hyponyms_for(_wn, token)),
        )
    else:
        collectors = (_synonym_candidates, _hypernym_candidates, _hyponym_candidates)

    known = set(seen)
    selected: list[str] = []

    for token in tokens:
        token_added = 0
        for collector in collectors:
            for candidate in collector(wn, token):
                if len(selected) >= max_expansions:
                    return selected
                if token_added >= max_per_token:
                    break
                if not is_valid_wordnet_candidate(candidate, token, known):
                    continue
                selected.append(candidate)
                known.add(candidate)
                token_added += 1
            if token_added >= max_per_token or len(selected) >= max_expansions:
                break

    return selected


class WordNetLexicalExpander:
    """Append-only WordNet expansion at the text level.

    WordNet lemma lookups (synonyms, hypernyms, hyponyms) are cached per token
    on this instance to avoid repeated traversal during benchmarks.
    """

    def __init__(self, max_per_token: int = 1) -> None:
        self.max_per_token = max_per_token
        self.last_mode = "none"
        self.last_note = ""
        self._token_cache = WordNetTokenCache()

    def cache_stats(self) -> dict[str, int]:
        """Return per-expander WordNet lookup cache statistics."""
        return self._token_cache.stats()

    def expand(self, text: str, max_expansions: int = 2) -> str:
        """Expand query text using WordNet; return original text on failure."""
        self.last_mode = "none"
        self.last_note = ""

        if not text.strip() or max_expansions <= 0:
            return text

        wn = WordNetResource.get()
        if wn is None:
            self.last_mode = "unavailable"
            self.last_note = (
                "WordNet resources unavailable; Phase 2 expansion skipped."
            )
            return text

        tokens = tokenize_query(text)
        original_seen = set(tokens)
        candidates = collect_wordnet_candidates(
            wn,
            tokens,
            seen=original_seen,
            max_expansions=max_expansions,
            max_per_token=self.max_per_token,
            cache=self._token_cache,
        )

        if not candidates:
            self.last_mode = "wordnet_no_candidates"
            self.last_note = "WordNet found no acceptable candidates; query unchanged."
            return text

        expanded = append_synonyms_deterministic(
            text,
            candidates,
            seen=set(original_seen),
            max_expansions=max_expansions,
        )
        if expanded == text:
            self.last_mode = "wordnet_filtered"
            self.last_note = "WordNet candidates were filtered; query unchanged."
            return text

        self.last_mode = "wordnet"
        self.last_note = (
            f"WordNet expansion applied (max={max_expansions}, "
            f"per_token={self.max_per_token})."
        )
        return expanded


class WordNetQueryExpander(BaseQueryExpander):
    """Phase 2 query expander wrapping WordNet lexical expansion."""

    def __init__(self, config: RefinementConfig) -> None:
        self.config = config
        self._lexical = WordNetLexicalExpander(
            max_per_token=config.max_expansions_per_token,
        )

    def expand(self, query: Query, context: Any | None = None) -> ExpandedQuery:
        _ = context
        if not query.text.strip():
            return ExpandedQuery(
                original=query,
                query=query,
                notes=["empty query: WordNet expansion skipped"],
            )

        expanded_text = self._lexical.expand(
            query.text,
            max_expansions=self.config.max_expansions,
        )
        notes: list[str] = []
        if self._lexical.last_note:
            notes.append(self._lexical.last_note)

        steps: list[RefinementStep] = []
        if expanded_text != query.text:
            steps.append(
                RefinementStep(
                    name="wordnet_expansion",
                    before=query.text,
                    after=expanded_text,
                )
            )

        return ExpandedQuery(
            original=query,
            query=Query(query_id=query.query_id, text=expanded_text),
            steps=steps,
            notes=notes,
            metadata={"strategy": "wordnet", "mode": self._lexical.last_mode},
        )
