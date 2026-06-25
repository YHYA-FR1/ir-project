"""Canonical document resolution for runtime, evaluation, and analysis.

Priority order for every doc_id lookup:
1. In-memory indexed corpus slice
2. PostgreSQL document store (when enabled)
3. ir_datasets streaming fallback (with process-local cache)
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any

import config
from utils.schemas import Document


@dataclass
class DocumentResolutionLayer:
    """First-class document text resolver shared across all runtime paths."""

    dataset_name: str
    in_memory: dict[str, Document]
    document_store: Any | None = None
    _stream_cache: dict[str, Document] = field(default_factory=dict, repr=False)

    def resolve(self, doc_id: str) -> Document | None:
        """Resolve one document using the canonical priority order."""
        normalized = str(doc_id)

        cached = self.in_memory.get(normalized)
        if cached is not None:
            return cached

        if self.document_store is not None:
            try:
                stored = self.document_store.get_by_id(
                    normalized,
                    dataset_name=self.dataset_name,
                )
            except Exception:
                stored = None
            if stored is not None:
                self._remember_stream(stored)
                return stored

        streamed = self._stream_cache.get(normalized)
        if streamed is not None:
            return streamed

        from dataset.loader import load_document_by_id

        loaded = load_document_by_id(normalized, dataset_name=self.dataset_name)
        if loaded is not None:
            self._remember_stream(loaded)
        return loaded

    def resolve_many(self, doc_ids: Iterable[str]) -> dict[str, Document]:
        """Batch-resolve documents, skipping unknown ids."""
        resolved: dict[str, Document] = {}
        for doc_id in doc_ids:
            document = self.resolve(doc_id)
            if document is not None:
                resolved[str(doc_id)] = document
        return resolved

    def in_memory_map(self) -> dict[str, Document]:
        """Return the indexed in-memory corpus map (for PRF and retriever context)."""
        return self.in_memory

    def as_mapping(self) -> Mapping[str, Document]:
        """Mapping view for APIs that expect a read-only document dict."""
        return _ResolverMapping(self)

    def _remember_stream(self, document: Document) -> None:
        self._stream_cache[str(document.doc_id)] = document


class _ResolverMapping(Mapping[str, Document]):
    """Lazy mapping that resolves through ``DocumentResolutionLayer``."""

    def __init__(self, resolver: DocumentResolutionLayer) -> None:
        self._resolver = resolver

    def __getitem__(self, key: str) -> Document:
        document = self._resolver.resolve(key)
        if document is None:
            raise KeyError(key)
        return document

    def __iter__(self):
        seen: set[str] = set()
        for doc_id in self._resolver.in_memory:
            seen.add(doc_id)
            yield doc_id
        for doc_id in self._resolver._stream_cache:
            if doc_id not in seen:
                yield doc_id

    def __len__(self) -> int:
        return len(list(self))


def create_document_resolution_layer(
    *,
    dataset_name: str,
    documents: list[Document],
    document_store: Any | None = None,
) -> DocumentResolutionLayer:
    """Build the shared resolver for a runtime session or evaluation run."""
    if document_store is None and config.DOCUMENT_STORE_ENABLED:
        from dataset.document_store.factory import get_document_store

        document_store = get_document_store()

    return DocumentResolutionLayer(
        dataset_name=dataset_name,
        in_memory={doc.doc_id: doc for doc in documents},
        document_store=document_store,
    )
