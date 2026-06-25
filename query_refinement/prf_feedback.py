"""Retriever-neutral PRF feedback schema (transformer input only)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from utils.schemas import Tokens

# Metadata keys that tie feedback to a specific retrieval implementation.
RETRIEVER_SPECIFIC_METADATA_KEYS: frozenset[str] = frozenset(
    {
        "model",
        "embedding",
        "embeddings",
        "vector",
        "vectors",
        "sparse",
        "inverted_index",
        "tfidf",
        "tf-idf",
        "bm25",
        "hybrid",
        "postings",
        "doc_vector",
        "query_vector",
        "retriever",
        "retriever_type",
    }
)


@dataclass(frozen=True)
class FeedbackDocument:
    """Generic first-pass feedback document for PRF (retriever-agnostic).

    Pipeline converts ranked retriever output into this shape
    before calling PRF. PRF must only read these fields — never retriever internals.
    """

    doc_id: str
    content: str = ""
    tokens: Tokens | None = None
    score: float | None = None
    rank: int = 0
    metadata: dict[str, Any] = field(default_factory=dict)


def validate_feedback_document_neutral(doc: FeedbackDocument) -> None:
    """Raise when feedback carries retriever-specific metadata."""
    for key in doc.metadata:
        normalized = key.lower().replace("-", "_")
        if normalized in RETRIEVER_SPECIFIC_METADATA_KEYS:
            raise ValueError(
                f"FeedbackDocument metadata key {key!r} is retriever-specific"
            )
        if any(term in normalized for term in ("embedding", "vector", "tfidf", "bm25")):
            raise ValueError(
                f"FeedbackDocument metadata key {key!r} appears retriever-specific"
            )


def validate_feedback_documents_neutral(docs: list[FeedbackDocument]) -> None:
    """Validate a feedback batch is retriever-neutral."""
    for doc in docs:
        validate_feedback_document_neutral(doc)
