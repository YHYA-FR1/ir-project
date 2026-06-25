"""Adapters for Phase 4 semantic expansion (no retrieval imports)."""

from __future__ import annotations

import re
from typing import Any, Callable

from query_refinement.embedding_context import EmbeddingExpansionContext, TextEncoder
from query_refinement.synonym_expansion import tokenize_query
from utils.schemas import Document

GENERIC_SEMANTIC_TERMS: frozenset[str] = frozenset(
    {
        "thing",
        "things",
        "object",
        "objects",
        "entity",
        "entities",
        "document",
        "documents",
        "text",
        "word",
        "words",
        "information",
        "data",
        "item",
        "items",
        "content",
        "result",
        "results",
        "model",
        "system",
        "method",
        "approach",
        "use",
        "used",
        "using",
        "something",
        "someone",
        "area",
        "part",
    }
)

_TOKEN_PATTERN = re.compile(r"\w+(?:'\w+)?", re.UNICODE)


def extract_vocabulary_from_documents(
    documents: dict[str, Document] | list[Document],
    *,
    min_token_length: int = 3,
    max_vocabulary_size: int = 500,
) -> tuple[str, ...]:
    """Build a deterministic semantic vocabulary from corpus document text."""
    if isinstance(documents, dict):
        doc_list = list(documents.values())
    else:
        doc_list = list(documents)

    terms: set[str] = set()
    for document in sorted(doc_list, key=lambda doc: doc.doc_id):
        for token in _TOKEN_PATTERN.findall(document.text.lower()):
            if len(token) >= min_token_length and token not in GENERIC_SEMANTIC_TERMS:
                terms.add(token)

    return tuple(sorted(terms)[:max_vocabulary_size])


def build_embedding_expansion_context(
    *,
    documents: dict[str, Document],
    encode: TextEncoder,
    vocabulary: tuple[str, ...] | list[str] | None = None,
    prepare_query: Callable[[str], str] | None = None,
    prepare_term: Callable[[str], str] | None = None,
) -> EmbeddingExpansionContext:
    """Build a semantic expansion context from an encoder and optional vocabulary."""
    vocab = (
        tuple(vocabulary)
        if vocabulary is not None
        else extract_vocabulary_from_documents(documents)
    )
    return EmbeddingExpansionContext(
        vocabulary=vocab,
        encode=encode,
        prepare_query=prepare_query or (lambda text: text.strip()),
        prepare_term=prepare_term or (lambda text: text.strip()),
        documents=documents,
        vocabulary_source="corpus" if vocabulary is None else "explicit",
    )


def passes_semantic_similarity_floor(
    similarity: float,
    top_similarity: float,
    *,
    min_relative_similarity: float,
) -> bool:
    """Reject neighbors too weak relative to the best match (anti-drift)."""
    if top_similarity <= 0.0:
        return False
    return similarity >= top_similarity * min_relative_similarity


def is_valid_semantic_candidate(term: str, query_tokens: set[str]) -> bool:
    """Filter semantic expansion candidates for search-safe append."""
    if not term or term in query_tokens:
        return False
    if len(term) < 2:
        return False
    if term in GENERIC_SEMANTIC_TERMS:
        return False
    if len(term.split()) > 3:
        return False
    return True


def cosine_similarities(query_vector: Any, term_vectors: Any) -> list[float]:
    """Compute cosine similarity between one query vector and term rows."""
    import numpy as np

    query = np.asarray(query_vector, dtype=float)
    matrix = np.asarray(term_vectors, dtype=float)
    if matrix.size == 0:
        return []

    query_norm = float(np.linalg.norm(query))
    if query_norm == 0.0:
        return [0.0] * len(matrix)

    doc_norms = np.linalg.norm(matrix, axis=1)
    safe_norms = np.where(doc_norms == 0.0, 1.0, doc_norms)
    sims = matrix @ query / (safe_norms * query_norm)
    sims = np.where(doc_norms == 0.0, 0.0, sims)
    return [float(value) for value in sims]


def rank_semantic_neighbors(
    query_vector: Any,
    vocabulary: tuple[str, ...],
    term_vectors: Any,
    *,
    neighbor_pool: int,
) -> list[tuple[str, float]]:
    """Rank vocabulary terms by cosine similarity (top-N pool, deterministic)."""
    if not vocabulary or neighbor_pool <= 0:
        return []

    sims = cosine_similarities(query_vector, term_vectors)
    ranked = sorted(
        zip(vocabulary, sims),
        key=lambda item: (-item[1], item[0]),
    )
    return ranked[:neighbor_pool]


def query_token_set(query_text: str) -> set[str]:
    return set(tokenize_query(query_text))
