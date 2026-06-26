"""Level-1 spell correction using a dynamically loaded English lexicon."""

from __future__ import annotations

import re
from typing import Callable

from query_refinement.base import SpellCorrector

_ALPHABET = "abcdefghijklmnopqrstuvwxyz"
LexiconProvider = Callable[[], set[str]]


def _edit_distance_one_candidates(token: str) -> set[str]:
    """Generate lowercase tokens one edit away from ``token``."""
    if not token:
        return set()

    candidates: set[str] = set()
    for index in range(len(token) + 1):
        left, right = token[:index], token[index:]
        if right:
            candidates.add(left + right[1:])
        for letter in _ALPHABET:
            candidates.add(left + letter + right)
        if right:
            for letter in _ALPHABET:
                candidates.add(left + letter + right[1:])
    for index in range(len(token) - 1):
        swapped = token[:index] + token[index + 1] + token[index] + token[index + 2 :]
        candidates.add(swapped)
    candidates.discard(token)
    return candidates


class EnglishLexicon:
    """Lazy NLTK English word list (downloaded on first use, not stored in repo)."""

    _words: set[str] | None = None
    _last_error: str | None = None

    @classmethod
    def get(cls) -> set[str]:
        if cls._words is not None:
            return cls._words

        try:
            import nltk
            from nltk.corpus import words as nltk_words

            nltk.download("words", quiet=True)
            cls._words = {
                word.lower()
                for word in nltk_words.words()
                if word.isalpha() and len(word) >= 2
            }
            cls._last_error = None
        except Exception as exc:
            cls._last_error = str(exc)
            return set()

        return cls._words

    @classmethod
    def is_ready(cls) -> bool:
        return bool(cls.get())

    @classmethod
    def last_error(cls) -> str | None:
        return cls._last_error

    @classmethod
    def reset_for_tests(cls) -> None:
        cls._words = None
        cls._last_error = None


def warm_spell_lexicon() -> bool:
    """Eagerly load the English lexicon (e.g. on UI index build). Returns True if ready."""
    return EnglishLexicon.is_ready()


def default_lexicon_provider() -> set[str]:
    return EnglishLexicon.get()


class RuleBasedSpellCorrector:
    """Correct tokens against a dynamically provided lexicon (default: NLTK English)."""

    def __init__(self, lexicon_provider: LexiconProvider | None = None) -> None:
        self._lexicon_provider = lexicon_provider or default_lexicon_provider

    def correct(self, text: str) -> str:
        """Correct spelling mistakes while preserving punctuation spacing."""
        if not text.strip():
            return text

        lexicon = self._lexicon_provider()
        parts = re.split(r"(\W+)", text)
        corrected_parts: list[str] = []
        for part in parts:
            if re.fullmatch(r"\w+(?:'\w+)?", part):
                corrected_parts.append(self._correct_token(part.lower(), lexicon))
            else:
                corrected_parts.append(part)
        return "".join(corrected_parts)

    def _correct_token(self, token: str, lexicon: set[str]) -> str:
        if not lexicon or len(token) < 3 or token in lexicon:
            return token
        match = self._best_lexicon_neighbor(token, lexicon)
        return match if match is not None else token

    def _best_lexicon_neighbor(self, token: str, lexicon: set[str]) -> str | None:
        neighbors = _edit_distance_one_candidates(token) & lexicon
        if not neighbors:
            return None
        if len(neighbors) == 1:
            return next(iter(neighbors))
        # Prefer insertions (missing final letters) over same-length substitutions.
        return sorted(
            neighbors,
            key=lambda term: (
                abs(len(term) - len(token)),
                0 if len(term) > len(token) else 1,
                term,
            ),
        )[0]


class PassthroughSpellCorrector:
    """No-op spell corrector for disabled refinement steps."""

    def correct(self, text: str) -> str:
        return text
