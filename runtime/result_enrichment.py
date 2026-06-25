"""Search-result enrichment via the canonical document resolution layer."""

from __future__ import annotations

from typing import Any, Iterable

from runtime.document_resolution import DocumentResolutionLayer
from utils.doc_display import display_doc_number, display_title, passage_number
from utils.schemas import RunResults, SearchResult


def enrich_search_result(
    result: SearchResult,
    resolver: DocumentResolutionLayer,
) -> dict[str, Any]:
    """Attach resolved document fields to one ranked search result."""
    document = resolver.resolve(result.doc_id)
    text = document.text if document else None
    title_value = document.title if document else None
    payload: dict[str, Any] = {
        "rank": result.rank,
        "doc_id": result.doc_id,
        "doc_number": passage_number(result.doc_id),
        "doc_label": display_doc_number(result.doc_id),
        "score": round(float(result.score), 4),
        "model": result.model,
        "title": display_title(title=title_value, text=text, doc_id=result.doc_id),
        "full_text": text or "",
        "text_resolved": document is not None,
        "resolution_source": _resolution_source(result.doc_id, resolver, document),
    }
    return payload


def enrich_search_results(
    results: list[SearchResult],
    resolver: DocumentResolutionLayer,
) -> list[dict[str, Any]]:
    """Enrich a ranked result list for API or artifact export."""
    return [enrich_search_result(result, resolver) for result in results]


def build_run_result_document_index(
    run_results: RunResults,
    resolver: DocumentResolutionLayer,
) -> dict[str, dict[str, str]]:
    """Map query_id → doc_id → full text for evaluation/debug artifacts."""
    index: dict[str, dict[str, str]] = {}
    for query_id, ranked in run_results.items():
        doc_ids = [result.doc_id for result in ranked]
        resolved = resolver.resolve_many(doc_ids)
        index[str(query_id)] = {
            doc_id: document.text for doc_id, document in resolved.items()
        }
    return index


def build_document_text_index(
    doc_ids: Iterable[str],
    resolver: DocumentResolutionLayer,
) -> dict[str, str]:
    """Flat doc_id → full text map for error-analysis exports."""
    resolved = resolver.resolve_many(doc_ids)
    return {doc_id: document.text for doc_id, document in resolved.items()}


def _resolution_source(
    doc_id: str,
    resolver: DocumentResolutionLayer,
    document: Any | None,
) -> str:
    if document is None:
        return "unresolved"
    normalized = str(doc_id)
    if normalized in resolver.in_memory:
        return "in_memory"
    if normalized in resolver._stream_cache:
        if resolver.document_store is not None:
            return "postgresql_or_stream"
        return "stream"
    return "postgresql_or_stream"
