"""Pure-data adapters for Phase 3 PRF (no retriever references)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from preprocessing.preprocessing_manager import LexicalTextProfile
from query_refinement.prf_context import PRFContext
from query_refinement.prf_feedback import FeedbackDocument
from utils.schemas import Document, Tokens


@dataclass(frozen=True)
class WeightedFeedbackDoc:
    """Retriever-neutral feedback document with rank/score for PRF weighting."""

    doc_id: str
    rank: int
    score: float | None
    tokens: Tokens

# PRF extracts lexical tokens from feedback documents; dense-only paths are not supported.
PRF_LEXICAL_MODELS: frozenset[str] = frozenset({"tfidf", "bm25"})
PRF_EMBEDDING_DISABLED_MESSAGE = (
    "PRF disabled for embedding model: lexical-only design"
)
PRF_HYBRID_DISABLED_MESSAGE = (
    "PRF disabled for hybrid model by default: requires lexical profile injection"
)


def is_lexical_prf_profile(profile: Any) -> bool:
    """Return True when *profile* yields token lists suitable for lexical PRF."""
    if profile is None:
        return False
    if getattr(profile, "profile_name", None) != "lexical_full":
        return False
    if not hasattr(profile, "process_query") or not hasattr(profile, "process_document"):
        return False
    return True


def resolve_text_profile(context: PRFContext | None) -> LexicalTextProfile | None:
    """Resolve the lexical preprocessing profile from PRF context data only."""
    if context is None or context.text_profile is None:
        return None
    if is_lexical_prf_profile(context.text_profile):
        return context.text_profile
    return None


def explicit_prf_disable_message(model_name: str, reason: str) -> str | None:
    """Return a user-visible disable message for unsupported PRF models."""
    if model_name == "embedding":
        return PRF_EMBEDDING_DISABLED_MESSAGE
    if model_name == "hybrid":
        return PRF_HYBRID_DISABLED_MESSAGE
    if reason == "lexical_retrieval_only":
        return f"PRF disabled for {model_name!r}: lexical-only design"
    if reason == "not_in_enabled_models":
        return f"PRF disabled for {model_name!r}: not in prf_enabled_models"
    if reason == "missing_lexical_profile":
        return f"PRF disabled for {model_name!r}: missing lexical_full profile"
    return None


def classify_prf_model_support(
    model_name: str,
    *,
    enabled_models: tuple[str, ...],
    profile: Any,
) -> tuple[bool, str]:
    """Classify whether PRF can run for *model_name* with the resolved profile."""
    if model_name not in enabled_models:
        return False, "not_in_enabled_models"
    if model_name not in PRF_LEXICAL_MODELS:
        return False, "lexical_retrieval_only"
    if not is_lexical_prf_profile(profile):
        return False, "missing_lexical_profile"
    return True, "supported"


def model_supported(model_name: str, enabled_models: tuple[str, ...]) -> bool:
    return model_name in enabled_models


def tokens_for_feedback_document(
    doc: FeedbackDocument,
    *,
    documents: dict[str, Document],
    profile: LexicalTextProfile,
) -> Tokens:
    """Resolve tokens for a feedback document using only neutral PRF inputs."""
    if doc.tokens:
        return list(doc.tokens)
    if doc.content.strip():
        return profile.process_document(doc.content)
    corpus_doc = documents.get(doc.doc_id)
    if corpus_doc is None:
        return []
    return profile.process_document(corpus_doc.text)


def collect_feedback_document_tokens(
    feedback_documents: list[FeedbackDocument],
    *,
    documents: dict[str, Document],
    profile: LexicalTextProfile,
) -> list[tuple[int, Tokens]]:
    """Collect ranked feedback document tokens in retrieval order."""
    weighted = collect_weighted_feedback_documents(
        feedback_documents,
        documents=documents,
        profile=profile,
    )
    return [(doc.rank, doc.tokens) for doc in weighted]


def collect_weighted_feedback_documents(
    feedback_documents: list[FeedbackDocument],
    *,
    documents: dict[str, Document],
    profile: LexicalTextProfile,
) -> list[WeightedFeedbackDoc]:
    """Collect feedback documents with rank, score, and tokens for PRF weighting."""
    feedback: list[WeightedFeedbackDoc] = []
    for doc in feedback_documents:
        tokens = tokens_for_feedback_document(
            doc,
            documents=documents,
            profile=profile,
        )
        if tokens:
            feedback.append(
                WeightedFeedbackDoc(
                    doc_id=doc.doc_id,
                    rank=doc.rank,
                    score=doc.score,
                    tokens=tokens,
                )
            )
    return feedback
