"""Tests for the PostgreSQL document store."""

from __future__ import annotations

import os
from dataclasses import replace
from unittest.mock import MagicMock, patch

import pytest

import config
from dataset.document_store.config import DocumentStoreConfig
from dataset.document_store.factory import get_document_store, reset_document_store_cache
from dataset.document_store.repository import PostgreSQLDocumentStore
from ui.services import IRWebService, _serialize_result
from utils.schemas import Document, SearchResult

pytestmark_integration = pytest.mark.skipif(
    os.environ.get("IR_DOCUMENT_STORE_RUN_INTEGRATION", "").lower()
    not in ("1", "true", "yes", "on"),
    reason="Set IR_DOCUMENT_STORE_RUN_INTEGRATION=1 to run PostgreSQL integration tests.",
)


def _integration_settings() -> DocumentStoreConfig:
    return replace(
        DocumentStoreConfig.from_project_config(),
        enabled=True,
        table_name=os.environ.get(
            "IR_DOCUMENT_STORE_TEST_TABLE",
            "ir_documents_test",
        ),
    )


@pytest.fixture(autouse=True)
def _reset_store_cache() -> None:
    reset_document_store_cache()
    yield
    reset_document_store_cache()


def test_document_store_disabled_by_default() -> None:
    settings = DocumentStoreConfig(
        database_url="postgresql://localhost/test",
        table_name="ir_documents",
        batch_size=100,
        enabled=False,
    )
    store = get_document_store(settings=settings)
    assert store is None


def test_build_document_model_is_cached_for_same_table() -> None:
    from dataset.document_store.models import build_document_model

    first = build_document_model("ir_documents_cache_test")
    second = build_document_model("ir_documents_cache_test")
    assert first is second


def test_row_payload_maps_document_fields() -> None:
    store = PostgreSQLDocumentStore(
        DocumentStoreConfig(
            database_url="postgresql://localhost/test",
            table_name="ir_documents_test",
            batch_size=10,
            enabled=True,
        )
    )
    payload = store._row_payload(
        Document(doc_id="d1", title="Title", text="Body text"),
        dataset_name=config.DATASET_NAME,
        metadata={"source": "test"},
    )
    assert payload["doc_id"] == "d1"
    assert payload["title"] == "Title"
    assert payload["content"] == "Body text"
    assert payload["dataset_name"] == config.DATASET_NAME


def test_row_payload_preserves_long_titles() -> None:
    store = PostgreSQLDocumentStore(
        DocumentStoreConfig(
            database_url="postgresql://localhost/test",
            table_name="ir_documents_test",
            batch_size=10,
            enabled=True,
        )
    )
    long_title = "x" * 1500
    payload = store._row_payload(
        Document(doc_id="d1", title=long_title, text="Body text"),
        dataset_name=config.DATASET_NAME,
        metadata=None,
    )
    assert len(payload["title"]) == 1500


def test_document_resolution_layer_uses_postgres_after_memory() -> None:
    from runtime.document_resolution import DocumentResolutionLayer

    mock_store = MagicMock()
    mock_store.get_by_id.return_value = Document(
        doc_id="remote_doc",
        title="Remote",
        text="Full remote document body.",
    )
    resolver = DocumentResolutionLayer(
        dataset_name=config.DATASET_NAME,
        in_memory={},
        document_store=mock_store,
    )
    doc = resolver.resolve("remote_doc")
    assert doc is not None
    assert doc.text == "Full remote document body."
    mock_store.get_by_id.assert_called_once_with(
        "remote_doc",
        dataset_name=config.DATASET_NAME,
    )


def test_serialize_result_uses_store_resolver() -> None:
    doc = Document(doc_id="d42", title="Example", text="Complete original passage.")
    payload = _serialize_result(
        SearchResult(doc_id="d42", score=0.8, rank=1, model="tfidf"),
        lambda doc_id: doc if doc_id == "d42" else None,
        query_text="passage",
    )
    assert payload["full_text"] == "Complete original passage."
    assert payload["title"] == "Example"


@pytestmark_integration
def test_postgres_roundtrip_and_top_k_display() -> None:
    settings = _integration_settings()
    store = PostgreSQLDocumentStore(settings)
    dataset_name = "__pytest__"
    sample = Document(
        doc_id="__pytest_roundtrip__",
        title="Integration",
        text="Integration test document body with full content.",
    )
    store.upsert_documents([sample], dataset_name=dataset_name)
    loaded = store.get_by_id(sample.doc_id, dataset_name=dataset_name)
    assert loaded is not None
    assert loaded.text == sample.text

    payload = _serialize_result(
        SearchResult(doc_id=sample.doc_id, score=1.0, rank=1, model="tfidf"),
        lambda doc_id: store.get_by_id(doc_id, dataset_name=dataset_name),
        query_text="content",
    )
    assert payload["full_text"] == sample.text
    store.close()


@pytestmark_integration
def test_postgres_ingest_skips_existing_dataset() -> None:
    from dataset.document_store.ingest import ingest_documents

    settings = _integration_settings()
    store = PostgreSQLDocumentStore(settings)
    dataset_name = "__pytest_ingest__"
    store.upsert_documents(
        [Document(doc_id="seed", text="seed body")],
        dataset_name=dataset_name,
    )

    first = ingest_documents(dataset_name=dataset_name, limit=5, force=False)
    assert first.skipped_existing is True

    second = ingest_documents(dataset_name=dataset_name, limit=5, force=True)
    assert second.skipped_existing is False
    store.close()
