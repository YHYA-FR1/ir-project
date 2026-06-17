"""Level-1 deterministic rule-based spell correction."""

from __future__ import annotations

import re

from query_refinement.base_refiner import SpellCorrector

# Curated typo map for common IR/search queries. Extend as needed.
_COMMON_CORRECTIONS: dict[str, str] = {
    "teh": "the",
    "adn": "and",
    "serach": "search",
    "retreival": "retrieval",
    "retreive": "retrieve",
    "infomation": "information",
    "informtion": "information",
    "documnt": "document",
    "documnet": "document",
    "qurey": "query",
    "querry": "query",
    "recieve": "receive",
    "algoritm": "algorithm",
    "embeding": "embedding",
    "synonymn": "synonym",
    "relevence": "relevance",
    "judgement": "judgment",
}


class RuleBasedSpellCorrector:
    """Safe deterministic spell corrector using a fixed correction dictionary.

    Unknown tokens pass through unchanged. No external resources required.
    """

    def __init__(self, corrections: dict[str, str] | None = None) -> None:
        self._corrections = {
            key.lower(): value.lower()
            for key, value in (corrections or _COMMON_CORRECTIONS).items()
        }

    def correct(self, text: str) -> str:
        """Correct known spelling mistakes while preserving punctuation spacing."""
        if not text.strip():
            return text

        parts = re.split(r"(\W+)", text)
        corrected_parts: list[str] = []
        for part in parts:
            if re.fullmatch(r"\w+(?:'\w+)?", part):
                lower_part = part.lower()
                corrected_parts.append(self._corrections.get(lower_part, lower_part))
            else:
                corrected_parts.append(part)
        return "".join(corrected_parts)


class PassthroughSpellCorrector:
    """No-op spell corrector for disabled refinement steps."""

    def correct(self, text: str) -> str:
        return text
