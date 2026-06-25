"""Lazy factory for the shared document store instance."""

from __future__ import annotations

from dataset.document_store.config import DocumentStoreConfig
from dataset.document_store.exceptions import DocumentStoreError
from dataset.document_store.repository import PostgreSQLDocumentStore

_store: PostgreSQLDocumentStore | None = None
_store_failed = False


def get_document_store(
    *,
    settings: DocumentStoreConfig | None = None,
    required: bool = False,
) -> PostgreSQLDocumentStore | None:
    """Return a cached document store, or None when disabled/unavailable."""
    global _store, _store_failed

    resolved = settings or DocumentStoreConfig.from_project_config()
    if not resolved.enabled:
        if required:
            raise DocumentStoreError("Document store is disabled in configuration.")
        return None

    if _store_failed and settings is None:
        if required:
            raise DocumentStoreError("Document store initialization previously failed.")
        return None

    if _store is None or settings is not None:
        try:
            candidate = PostgreSQLDocumentStore(resolved)
            candidate.initialize()
            if settings is None:
                _store = candidate
                _store_failed = False
            return candidate
        except DocumentStoreError:
            if settings is None:
                _store_failed = True
            if required:
                raise
            return None

    return _store


def reset_document_store_cache() -> None:
    """Clear the cached store (for tests)."""
    global _store, _store_failed
    if _store is not None:
        _store.close()
    _store = None
    _store_failed = False
