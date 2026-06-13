"""Text preprocessing interface and stub implementation."""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from utils.schemas import Tokens


@runtime_checkable
class Preprocessor(Protocol):
    """Contract for text preprocessing services."""

    def preprocess(self, text: str) -> Tokens:
        """Convert raw text into a list of tokens."""
        ...


class TextPreprocessor:
    """Stub text preprocessor. Implementation pending."""

    def preprocess(self, text: str) -> Tokens:
        """Preprocess text into tokens."""
        raise NotImplementedError("Text preprocessing is not implemented yet.")


class PlaceholderTextPreprocessor:
    """Minimal placeholder preprocessor for pipeline sanity checks."""

    def preprocess(self, text: str) -> Tokens:
        """Return a simple whitespace tokenization without real NLP logic."""
        return text.lower().split()
