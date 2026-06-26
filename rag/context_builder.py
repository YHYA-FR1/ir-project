"""Build LLM context strings from retrieved documents.

Pipeline (explicit stages):

    Retrieved SearchResults
        → resolve full Document (title + text from corpus)
        → chunking (sentence-bounded splits for long passages)
        → context block assembly (bounded by max chunks / max length)
        → prompt → LLM

The LLM never receives document IDs alone — each chunk includes title and
substantive passage text from ``Document.text``.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from rag.models import RAGConfig, RAGSource
from rag.vector_store import ChunkHit
from utils.doc_display import display_doc_number, display_title, passage_number
from utils.schemas import Document, SearchResult

_SNIPPET_MAX = 320
_DEFAULT_CHUNK_SIZE = 800


@dataclass(frozen=True)
class DocumentChunk:
    """One passage slice fed to the LLM after retrieval + chunking."""

    doc_id: str
    title: str
    text: str
    chunk_index: int
    score: float
    rank: int

    def format_for_prompt(self, citation_index: int) -> str:
        title_line = f"title: {self.title}" if self.title else "title: (untitled)"
        doc_label = display_doc_number(self.doc_id)
        return (
            f"[{citation_index}] {doc_label} {title_line} "
            f"score={self.score:.4f} chunk={self.chunk_index + 1}\n"
            f"{self.text}"
        )


def build_snippet(document: Document, *, max_chars: int = _SNIPPET_MAX) -> str:
    """Create a short excerpt for citations and UI display."""
    parts: list[str] = []
    if document.title:
        parts.append(document.title.strip())
    if document.text:
        parts.append(document.text.strip())
    combined = " — ".join(parts) if parts else display_doc_number(document.doc_id)
    combined = re.sub(r"\s+", " ", combined)
    if len(combined) <= max_chars:
        return combined
    return combined[: max_chars - 3].rstrip() + "..."


def chunk_document_text(
    text: str,
    *,
    max_chars: int = _DEFAULT_CHUNK_SIZE,
) -> list[str]:
    """Split a long document into sentence-bounded chunks for the LLM context."""
    normalized = re.sub(r"\s+", " ", text.strip())
    if not normalized:
        return []

    if len(normalized) <= max_chars:
        return [normalized]

    sentences = re.split(r"(?<=[.!?])\s+", normalized)
    chunks: list[str] = []
    current = ""

    for sentence in sentences:
        sentence = sentence.strip()
        if not sentence:
            continue
        if len(sentence) > max_chars:
            if current:
                chunks.append(current)
                current = ""
            for offset in range(0, len(sentence), max_chars):
                chunks.append(sentence[offset : offset + max_chars])
            continue

        candidate = f"{current} {sentence}".strip() if current else sentence
        if len(candidate) <= max_chars:
            current = candidate
        else:
            if current:
                chunks.append(current)
            current = sentence

    if current:
        chunks.append(current)

    return chunks or [normalized[:max_chars]]


def build_document_chunks(
    result: SearchResult,
    document: Document | None,
    *,
    chunk_size: int,
) -> list[DocumentChunk]:
    """Chunk one retrieved document's title + full text for LLM grounding."""
    if document is None:
        fallback = f"(Document text unavailable for {display_doc_number(result.doc_id)})"
        return [
            DocumentChunk(
                doc_id=result.doc_id,
                title="",
                text=fallback,
                chunk_index=0,
                score=float(result.score),
                rank=int(result.rank),
            )
        ]

    raw_title = (document.title or "").strip()
    display = display_title(
        title=document.title,
        text=document.text,
        doc_id=document.doc_id,
    )
    body = (document.text or "").strip()
    if raw_title and body:
        source_text = f"{raw_title}. {body}"
    elif body:
        source_text = body
    elif display:
        source_text = display
    else:
        source_text = f"(Empty document body for {display_doc_number(document.doc_id)})"

    text_slices = chunk_document_text(source_text, max_chars=chunk_size)
    return [
        DocumentChunk(
            doc_id=result.doc_id,
            title=display,
            text=slice_text,
            chunk_index=index,
            score=float(result.score),
            rank=int(result.rank),
        )
        for index, slice_text in enumerate(text_slices)
    ]


def build_sources(
    results: list[SearchResult],
    documents: dict[str, Document],
) -> list[RAGSource]:
    """Map retrieval results to citation payloads (UI / API sources panel)."""
    sources: list[RAGSource] = []
    for result in results:
        document = documents.get(result.doc_id)
        doc_label = display_doc_number(result.doc_id)
        doc_number = passage_number(result.doc_id)
        if document is None:
            snippet = doc_label
            title = display_title(title=None, text=None, doc_id=result.doc_id)
        else:
            snippet = build_snippet(document)
            title = display_title(
                title=document.title,
                text=document.text,
                doc_id=result.doc_id,
            )
        sources.append(
            RAGSource(
                doc_id=result.doc_id,
                doc_number=doc_number,
                doc_label=doc_label,
                score=float(result.score),
                snippet=snippet,
                title=title,
                rank=int(result.rank),
            )
        )
    return sources


def build_context_block(
    results: list[SearchResult],
    documents: dict[str, Document],
    *,
    config: RAGConfig,
) -> tuple[str, list[RAGSource]]:
    """Assemble a bounded context block from chunked document passages."""
    if not results:
        return "No relevant documents were retrieved.", []

    chunk_size = getattr(config, "chunk_size", _DEFAULT_CHUNK_SIZE)
    limited_results = results[: config.top_k]

    # Stage 1–2: retrieve → chunk each document's full text
    all_chunks: list[DocumentChunk] = []
    for result in limited_results:
        document = documents.get(result.doc_id)
        all_chunks.extend(
            build_document_chunks(result, document, chunk_size=chunk_size)
        )

    if not all_chunks:
        return "No relevant documents were retrieved.", []

    # Stage 3: select chunks up to budget (max_context_chunks + max_context_length)
    selected_chunks: list[DocumentChunk] = []
    prompt_parts: list[str] = []
    total_length = 0
    cited_doc_ids: list[str] = []

    for chunk in all_chunks:
        if len(selected_chunks) >= config.max_context_chunks:
            break

        citation_index = len(selected_chunks) + 1
        formatted = chunk.format_for_prompt(citation_index)
        projected = total_length + len(formatted) + 2
        if projected > config.max_context_length and prompt_parts:
            break

        prompt_parts.append(formatted)
        selected_chunks.append(chunk)
        cited_doc_ids.append(chunk.doc_id)
        total_length = projected

    if not prompt_parts:
        first = all_chunks[0]
        prompt_parts = [first.format_for_prompt(1)]
        selected_chunks = [first]
        cited_doc_ids = [first.doc_id]

    # Sources for UI: one entry per retrieved doc (not per chunk)
    seen: set[str] = set()
    selected_sources: list[RAGSource] = []
    for result in limited_results:
        if result.doc_id in seen:
            continue
        seen.add(result.doc_id)
        for source in build_sources([result], documents):
            selected_sources.append(source)

    context_block = "\n\n".join(prompt_parts)
    return context_block, selected_sources


def build_context_from_chunk_hits(
    hits: list[ChunkHit],
    documents: dict[str, Document],
    *,
    config: RAGConfig,
) -> tuple[str, list[RAGSource]]:
    """Assemble LLM context directly from chunk-level retrieval hits."""
    if not hits:
        return "No relevant document chunks were retrieved.", []

    prompt_parts: list[str] = []
    selected_hits: list[ChunkHit] = []
    total_length = 0

    for hit in hits:
        if len(selected_hits) >= config.max_context_chunks:
            break
        citation_index = len(selected_hits) + 1
        title_line = f"title: {hit.title}" if hit.title else "title: (untitled)"
        doc_label = display_doc_number(hit.doc_id)
        formatted = (
            f"[{citation_index}] {doc_label} {title_line} "
            f"score={hit.score:.4f} chunk={hit.chunk_index + 1}\n"
            f"{hit.text}"
        )
        projected = total_length + len(formatted) + 2
        if projected > config.max_context_length and prompt_parts:
            break
        prompt_parts.append(formatted)
        selected_hits.append(hit)
        total_length = projected

    if not prompt_parts and hits:
        first = hits[0]
        title_line = f"title: {first.title}" if first.title else "title: (untitled)"
        prompt_parts = [
            f"[1] {display_doc_number(first.doc_id)} {title_line} "
            f"score={first.score:.4f} chunk={first.chunk_index + 1}\n"
            f"{first.text}"
        ]
        selected_hits = [first]

    seen_docs: set[str] = set()
    sources: list[RAGSource] = []
    for hit in selected_hits:
        if hit.doc_id in seen_docs:
            continue
        seen_docs.add(hit.doc_id)
        document = documents.get(hit.doc_id)
        doc_label = display_doc_number(hit.doc_id)
        if document is None:
            snippet = hit.text[:320]
            title = hit.title or doc_label
        else:
            snippet = build_snippet(document)
            title = display_title(
                title=document.title,
                text=document.text,
                doc_id=document.doc_id,
            )
        sources.append(
            RAGSource(
                doc_id=hit.doc_id,
                doc_number=passage_number(hit.doc_id),
                doc_label=doc_label,
                score=float(hit.score),
                snippet=snippet,
                title=title,
                rank=int(hit.rank),
            )
        )

    return "\n\n".join(prompt_parts), sources


def context_contains_document_text(
    context_block: str,
    document: Document,
    *,
    min_chars: int = 20,
) -> bool:
    """Return True when substantive document text appears in the LLM context."""
    body = (document.text or "").strip()
    if len(body) < min_chars:
        return body in context_block if body else False
    probe = body[: min(len(body), max(min_chars, 40))]
    return probe in context_block
