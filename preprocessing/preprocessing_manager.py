"""Unified preprocessing orchestration with explicit, symmetric profiles.

Every retrieval path selects a profile from this module.  Within each
profile, ``process_document`` and ``process_query`` invoke the same logic
so documents and queries cannot silently diverge.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Protocol, runtime_checkable

import config
from preprocessing.text_preprocessor import (
    EmbeddingTextPreparer,
    PlaceholderTextPreprocessor,
    Preprocessor,
    TextPreprocessor,
    create_preprocessor,
)
from utils.schemas import Tokens

PreprocessingProfileName = Literal[
    "lexical_full",
    "embedding_light",
    "stub_placeholder",
]


@runtime_checkable
class LexicalTextProfile(Protocol):
    """Token-level profile for lexical retrievers (TF-IDF, BM25)."""

    @property
    def profile_name(self) -> PreprocessingProfileName:
        ...

    def process_document(self, text: str) -> Tokens:
        ...

    def process_query(self, text: str) -> Tokens:
        ...


@runtime_checkable
class EmbeddingTextProfile(Protocol):
    """String-level profile for dense encoders (embeddings)."""

    @property
    def profile_name(self) -> PreprocessingProfileName:
        ...

    def process_document(self, text: str) -> str:
        ...

    def process_query(self, text: str) -> str:
        ...


@dataclass(frozen=True)
class LexicalFullProfile:
    """Full lexical pipeline: lowercase, punctuation, tokenize, stopwords, stem."""

    _preprocessor: Preprocessor

    @property
    def profile_name(self) -> PreprocessingProfileName:
        return "lexical_full"

    def process_document(self, text: str) -> Tokens:
        return self._preprocessor.preprocess(text)

    def process_query(self, text: str) -> Tokens:
        return self.process_document(text)

    def preprocess(self, text: str) -> Tokens:
        """Backward-compatible alias for the ``Preprocessor`` protocol."""
        return self.process_document(text)


@dataclass(frozen=True)
class EmbeddingLightProfile:
    """Light string normalization for embeddings — semantics preserved."""

    _preparer: EmbeddingTextPreparer

    @property
    def profile_name(self) -> PreprocessingProfileName:
        return "embedding_light"

    def process_document(self, text: str) -> str:
        return self._preparer.prepare(text)

    def process_query(self, text: str) -> str:
        return self.process_document(text)


@dataclass(frozen=True)
class StubPlaceholderProfile:
    """Whitespace tokenization for stub mode and contract tests."""

    _preprocessor: PlaceholderTextPreprocessor

    @property
    def profile_name(self) -> PreprocessingProfileName:
        return "stub_placeholder"

    def process_document(self, text: str) -> Tokens:
        return self._preprocessor.preprocess(text)

    def process_query(self, text: str) -> Tokens:
        return self.process_document(text)

    def preprocess(self, text: str) -> Tokens:
        """Backward-compatible alias for the ``Preprocessor`` protocol."""
        return self.process_document(text)


@dataclass(frozen=True)
class HybridPreprocessingBundle:
    """Explicit dual-profile bundle for hybrid retrieval."""

    lexical: LexicalFullProfile | StubPlaceholderProfile
    embedding: EmbeddingLightProfile

    @property
    def lexical_profile_name(self) -> PreprocessingProfileName:
        return self.lexical.profile_name

    @property
    def embedding_profile_name(self) -> PreprocessingProfileName:
        return self.embedding.profile_name


class PreprocessingManager:
    """Central coordinator — selects profiles by runtime mode and model type."""

    def __init__(self, runtime_mode: str) -> None:
        self._runtime_mode = runtime_mode
        if runtime_mode == "stub":
            stub_pp = PlaceholderTextPreprocessor()
            self._stub = StubPlaceholderProfile(stub_pp)
            self._lexical: LexicalFullProfile | StubPlaceholderProfile = self._stub
            self._embedding = EmbeddingLightProfile(EmbeddingTextPreparer())
        else:
            lexical_pp = create_preprocessor(runtime_mode)
            self._lexical = LexicalFullProfile(lexical_pp)
            self._embedding = EmbeddingLightProfile(EmbeddingTextPreparer())
            self._stub = StubPlaceholderProfile(PlaceholderTextPreprocessor())

    @property
    def runtime_mode(self) -> str:
        return self._runtime_mode

    @property
    def lexical(self) -> LexicalFullProfile | StubPlaceholderProfile:
        return self._lexical

    @property
    def embedding(self) -> EmbeddingLightProfile:
        return self._embedding

    @property
    def stub(self) -> StubPlaceholderProfile:
        return self._stub

    def profile_for_model(self, model_name: str) -> LexicalTextProfile | EmbeddingTextProfile:
        """Return the primary profile for a single-model retriever."""
        if model_name in (config.MODEL_NAMES["tfidf"], config.MODEL_NAMES["bm25"]):
            return self._lexical
        if model_name == config.MODEL_NAMES["embedding"]:
            return self._embedding
        if model_name == config.MODEL_NAMES["hybrid"]:
            raise ValueError(
                "Hybrid model requires hybrid_bundle(); use that for explicit dual profiles."
            )
        raise ValueError(f"Unknown model {model_name!r}")

    def hybrid_bundle(self) -> HybridPreprocessingBundle:
        """Return the explicit lexical + embedding profile pair for hybrid."""
        return HybridPreprocessingBundle(
            lexical=self._lexical,
            embedding=self._embedding,
        )

    def profile_label_for_model(self, model_name: str) -> str:
        """Human-readable profile description for logging and diagnostics."""
        if model_name in (config.MODEL_NAMES["tfidf"], config.MODEL_NAMES["bm25"]):
            return self._lexical.profile_name
        if model_name == config.MODEL_NAMES["embedding"]:
            return self._embedding.profile_name
        if model_name == config.MODEL_NAMES["hybrid"]:
            bundle = self.hybrid_bundle()
            return (
                f"hybrid({bundle.lexical_profile_name}+{bundle.embedding_profile_name})"
            )
        return "unknown"


def create_preprocessing_manager(runtime_mode: str) -> PreprocessingManager:
    """Factory for the preprocessing coordinator."""
    return PreprocessingManager(runtime_mode)


def lexical_profile_from_preprocessor(preprocessor: Preprocessor) -> LexicalFullProfile:
    """Adapter for legacy ``Preprocessor`` injection in tests."""
    return LexicalFullProfile(preprocessor)
