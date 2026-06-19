"""Text preprocessing implementation."""

from __future__ import annotations

import re
from typing import Literal, Protocol, runtime_checkable

from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
from nltk.tokenize import word_tokenize

from utils.schemas import Tokens

RuntimeModeName = Literal["stub", "integrated", "evaluation"]

_NLTK_RESOURCES: tuple[str, ...] = ("punkt_tab", "stopwords")


@runtime_checkable
class Preprocessor(Protocol):
    def preprocess(self, text: str) -> Tokens:
        ...


def ensure_nltk_resources() -> None:
    """Download required NLTK corpora if they are missing.

    Safe to call multiple times. Does not raise on download failure —
    ``TextPreprocessor`` construction will surface any remaining issues.
    """
    try:
        import nltk
    except ImportError as exc:
        raise RuntimeError(
            "NLTK is required for TextPreprocessor. Install with: pip install nltk"
        ) from exc

    for resource in _NLTK_RESOURCES:
        try:
            if resource == "punkt_tab":
                nltk.data.find("tokenizers/punkt_tab")
            elif resource == "stopwords":
                nltk.data.find("corpora/stopwords")
        except LookupError:
            nltk.download(resource, quiet=True)


class TextPreprocessor:
    """NLTK-based text preprocessor.

    Applies the same pipeline to every input string:
    lowercase → punctuation removal → tokenization → stopword removal → stemming.
    """

    def __init__(self) -> None:
        ensure_nltk_resources()
        self.stop_words = set(stopwords.words("english"))
        self.stemmer = PorterStemmer()

    def preprocess(self, text: str) -> Tokens:
        if not text or not text.strip():
            return []

        # lowercase
        text = text.lower()

        # remove punctuation and special chars
        text = re.sub(r"[^a-z0-9\s]", " ", text)

        # tokenize
        tokens = word_tokenize(text)

        # remove stopwords
        tokens = [t for t in tokens if t not in self.stop_words]

        # stemming
        tokens = [self.stemmer.stem(t) for t in tokens]

        return tokens


class PlaceholderTextPreprocessor:
    """Lightweight whitespace tokenizer for stub mode and contract tests."""

    def preprocess(self, text: str) -> Tokens:
        if not text or not text.strip():
            return []
        return text.lower().split()


class EmbeddingTextPreparer:
    """Light text normalization for dense encoders (Sentence Transformers).

    Preserves semantic signal: no stemming, no stopword removal.
    Applies only lowercase and whitespace collapse so the encoder
    receives natural-language text rather than stemmed token bags.
    """

    def prepare(self, text: str) -> str:
        if not text or not text.strip():
            return ""
        text = text.lower()
        text = re.sub(r"[^\w\s]", " ", text)
        collapsed = re.sub(r"\s+", " ", text).strip()
        return collapsed

    def __call__(self, text: str) -> str:
        return self.prepare(text)


def create_embedding_text_preparer() -> EmbeddingTextPreparer:
    """Factory for the embedding-specific light text preparation path."""
    return EmbeddingTextPreparer()


def create_preprocessor(mode: RuntimeModeName | str) -> Preprocessor:
    """Return the preprocessor appropriate for the given runtime mode.

    stub        → PlaceholderTextPreprocessor (no NLTK dependency)
    integrated  → TextPreprocessor (full NLTK pipeline)
    evaluation  → TextPreprocessor (full NLTK pipeline)
  """
    if mode == "stub":
        return PlaceholderTextPreprocessor()

    if mode in ("integrated", "evaluation"):
        try:
            return TextPreprocessor()
        except Exception as exc:
            raise RuntimeError(
                f"Failed to initialize TextPreprocessor for {mode!r} mode. "
                "Ensure NLTK resources are available: "
                "python -c \"import nltk; nltk.download('punkt_tab'); "
                "nltk.download('stopwords')\""
            ) from exc

    raise ValueError(
        f"Unknown runtime mode {mode!r}. Valid modes: stub, integrated, evaluation"
    )


def tokens_to_text(tokens: Tokens) -> str:
    """Join preprocessed tokens back into a single string for encoders."""
    return " ".join(tokens)
