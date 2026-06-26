"""Indexing-time document chunking for RAG vector store."""

from __future__ import annotations

import re
from dataclasses import dataclass

from utils.doc_display import display_title
from utils.schemas import Document


@dataclass(frozen=True)
class ChunkRecord:
    """One indexed passage unit stored in the chunk vector store."""

    chunk_id: str
    doc_id: str
    chunk_index: int
    text: str
    title: str = ""

    def to_dict(self) -> dict[str, str | int]:
        return {
            "chunk_id": self.chunk_id,
            "doc_id": self.doc_id,
            "chunk_index": self.chunk_index,
            "text": self.text,
            "title": self.title,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, object]) -> ChunkRecord:
        return cls(
            chunk_id=str(payload["chunk_id"]),
            doc_id=str(payload["doc_id"]),
            chunk_index=int(payload["chunk_index"]),
            text=str(payload["text"]),
            title=str(payload.get("title", "")),
        )


def make_chunk_id(doc_id: str, chunk_index: int) -> str:
    return f"{doc_id}::chunk_{chunk_index}"


def _normalize_whitespace(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip())


def split_text_with_overlap(
    text: str,
    *,
    max_chars: int,
    overlap: int,
) -> list[str]:
    """Split text into overlapping character-bounded chunks."""
    normalized = _normalize_whitespace(text)
    if not normalized:
        return []
    if len(normalized) <= max_chars:
        return [normalized]

    sentences = re.split(r"(?<=[.!?])\s+", normalized)
    raw_chunks: list[str] = []
    current = ""

    for sentence in sentences:
        sentence = sentence.strip()
        if not sentence:
            continue
        if len(sentence) > max_chars:
            if current:
                raw_chunks.append(current)
                current = ""
            for offset in range(0, len(sentence), max_chars):
                raw_chunks.append(sentence[offset : offset + max_chars])
            continue

        candidate = f"{current} {sentence}".strip() if current else sentence
        if len(candidate) <= max_chars:
            current = candidate
        else:
            if current:
                raw_chunks.append(current)
            current = sentence

    if current:
        raw_chunks.append(current)

    if not raw_chunks:
        return [normalized[:max_chars]]

    if overlap <= 0 or len(raw_chunks) == 1:
        return raw_chunks

    overlapped: list[str] = [raw_chunks[0]]
    for index in range(1, len(raw_chunks)):
        previous = overlapped[-1]
        tail = previous[-overlap:] if len(previous) > overlap else previous
        combined = f"{tail} {raw_chunks[index]}".strip()
        if len(combined) <= max_chars:
            overlapped.append(combined)
        else:
            overlapped.append(raw_chunks[index])
    return overlapped


def chunk_document_for_index(
    document: Document,
    *,
    chunk_size: int,
    chunk_overlap: int,
) -> list[ChunkRecord]:
    """Split one corpus document into ``ChunkRecord`` rows for indexing."""
    title = display_title(
        title=document.title,
        text=document.text,
        doc_id=document.doc_id,
    )
    raw_title = (document.title or "").strip()
    body = (document.text or "").strip()
    if raw_title and body:
        source_text = f"{raw_title}. {body}"
    elif body:
        source_text = body
    elif title:
        source_text = title
    else:
        source_text = f"(Empty document body for {document.doc_id})"

    slices = split_text_with_overlap(
        source_text,
        max_chars=chunk_size,
        overlap=chunk_overlap,
    )
    return [
        ChunkRecord(
            chunk_id=make_chunk_id(document.doc_id, index),
            doc_id=document.doc_id,
            chunk_index=index,
            text=slice_text,
            title=title,
        )
        for index, slice_text in enumerate(slices)
    ]


def build_corpus_chunks(
    documents: list[Document],
    *,
    chunk_size: int,
    chunk_overlap: int,
) -> list[ChunkRecord]:
    """Chunk every document in the active corpus slice."""
    records: list[ChunkRecord] = []
    for document in documents:
        records.extend(
            chunk_document_for_index(
                document,
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
            )
        )
    return records
