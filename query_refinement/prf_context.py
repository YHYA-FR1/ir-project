"""Context objects for Phase 3 PRF expansion (data-only)."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field, replace
from typing import Any

from preprocessing.preprocessing_manager import LexicalTextProfile
from query_refinement.prf_feedback import FeedbackDocument
from utils.schemas import Document, Qrels

ResolveDocText = Callable[[str], str]


@dataclass
class PRFContext:
    """Data context for transformer-only PRF expansion.

    Pass via ``refine(query, context=prf_context)`` when PRF is enabled.
    ``feedback_documents`` must be supplied by the pipeline after the first
    retrieval pass as retriever-neutral ``FeedbackDocument`` items.

    Optional ``retriever`` / ``search_kwargs`` are pipeline-only bookkeeping
    ignored by the PRF transformer (kept for backward-compatible orchestration).
    """

    model_name: str
    documents: dict[str, Document] = field(default_factory=dict)
    text_profile: LexicalTextProfile | None = None
    feedback_documents: list[FeedbackDocument] | None = None
    idf_weights: dict[str, float] | None = None
    qrels: Qrels | None = None
    retriever: Any | None = field(default=None, repr=False)
    search_kwargs: dict[str, Any] = field(default_factory=dict, repr=False)
    resolve_doc_text: ResolveDocText | None = field(default=None, repr=False)

    @property
    def feedback_results(self) -> list[FeedbackDocument] | None:
        """Backward-compatible alias for ``feedback_documents``."""
        return self.feedback_documents

    def get_document(self, doc_id: str) -> Document | None:
        return self.documents.get(doc_id)

    def with_feedback(self, documents: list[FeedbackDocument]) -> PRFContext:
        """Return a copy with pipeline-provided first-pass feedback documents."""
        return replace(self, feedback_documents=list(documents))
