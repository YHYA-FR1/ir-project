"""PostgreSQL-backed storage for original dataset documents."""

from dataset.document_store.config import DocumentStoreConfig
from dataset.document_store.exceptions import DocumentStoreError
from dataset.document_store.factory import get_document_store, reset_document_store_cache
from dataset.document_store.repository import PostgreSQLDocumentStore

__all__ = [
    "DocumentStoreConfig",
    "DocumentStoreError",
    "PostgreSQLDocumentStore",
    "get_document_store",
    "reset_document_store_cache",
]
