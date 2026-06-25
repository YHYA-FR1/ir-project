"""Data context for Phase 4 semantic (embedding) query expansion."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

from utils.schemas import Document

# Callable: list of prepared texts -> embedding matrix (n x dim).
TextEncoder = Callable[[list[str]], Any]


@dataclass
class EmbeddingExpansionContext:
    """Semantic expansion context (encoder signal only — not retrieval).

    Pass via ``refine(query, context=...)`` when embedding expansion is enabled.
    The encoder must match the project's embedding stack; PRF/retrieval are not
    invoked from this context.

    Expansion candidates come from ``vocabulary``, which should be built from
    corpus document text (see ``extract_vocabulary_from_documents``). The
    encoder supplies vectors only; it does not define the candidate term set.
    """

    vocabulary: tuple[str, ...]
    encode: TextEncoder
    prepare_query: Callable[[str], str] = field(default=lambda text: text.strip())
    prepare_term: Callable[[str], str] = field(default=lambda text: text.strip())
    documents: dict[str, Document] = field(default_factory=dict)
    vocabulary_source: str = "corpus"
    _cached_term_matrix: Any = field(default=None, repr=False, compare=False)
    _cached_vocab_key: tuple[str, ...] | None = field(default=None, repr=False, compare=False)

    def encode_vocabulary_terms(self) -> Any:
        """Return embedding matrix for corpus vocabulary (cached per context instance)."""
        if (
            self._cached_term_matrix is not None
            and self._cached_vocab_key == self.vocabulary
        ):
            return self._cached_term_matrix

        prepared_terms = [self.prepare_term(term) for term in self.vocabulary]
        matrix = self.encode(prepared_terms)
        self._cached_term_matrix = matrix
        self._cached_vocab_key = self.vocabulary
        return matrix

    def with_vocabulary(self, terms: list[str]) -> EmbeddingExpansionContext:
        """Return a copy with an explicit vocabulary (sorted, deduplicated)."""
        from dataclasses import replace

        unique = tuple(sorted({term.lower().strip() for term in terms if term.strip()}))
        return replace(
            self,
            vocabulary=unique,
            vocabulary_source="explicit",
            _cached_term_matrix=None,
            _cached_vocab_key=None,
        )
