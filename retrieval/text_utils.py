"""Shared text tokenization helpers for retrieval modules."""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from utils.schemas import Tokens


@runtime_checkable
class Tokenizer(Protocol):
    """Minimal tokenizer contract compatible with preprocessing.Preprocessor."""

    def preprocess(self, text: str) -> Tokens:
        """Convert raw text into a list of tokens."""
        ...


class FallbackTokenizer:
    """Minimal whitespace tokenizer used when no preprocessor is injected."""

    def preprocess(self, text: str) -> Tokens:
        """Return a simple lowercase whitespace tokenization."""
        return text.lower().split()


def tokenize(text: str, preprocessor: Tokenizer | None = None) -> Tokens:
    """Tokenize text with an injected preprocessor or the fallback tokenizer."""
    tokenizer = preprocessor or FallbackTokenizer()
    return tokenizer.preprocess(text)
