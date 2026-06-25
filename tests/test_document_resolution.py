"""Tests for runtime document resolution."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import config
from runtime.document_resolution import DocumentResolutionLayer
from runtime.result_enrichment import enrich_search_result
from utils.schemas import Document, SearchResult


def test_resolve_prefers_in_memory_before_postgres() -> None:
    mock_store = MagicMock()
    mock_store.get_by_id.return_value = Document(
        doc_id="d1",
        text="postgres body",
    )
    resolver = DocumentResolutionLayer(
        dataset_name=config.DATASET_NAME,
        in_memory={"d1": Document(doc_id="d1", text="memory body")},
        document_store=mock_store,
    )
    doc = resolver.resolve("d1")
    assert doc is not None
    assert doc.text == "memory body"
    mock_store.get_by_id.assert_not_called()


@patch("dataset.loader.load_document_by_id")
def test_resolve_falls_back_to_streaming_loader(mock_load: MagicMock) -> None:
    mock_load.return_value = Document(doc_id="streamed", text="streamed body")
    resolver = DocumentResolutionLayer(
        dataset_name=config.DATASET_NAME,
        in_memory={},
        document_store=None,
    )
    doc = resolver.resolve("streamed")
    assert doc is not None
    assert doc.text == "streamed body"
    mock_load.assert_called_once_with("streamed", dataset_name=config.DATASET_NAME)


def test_enrich_search_result_includes_full_text() -> None:
    resolver = DocumentResolutionLayer(
        dataset_name=config.DATASET_NAME,
        in_memory={"d1": Document(doc_id="d1", title="T", text="full passage")},
    )
    payload = enrich_search_result(
        SearchResult(doc_id="d1", score=0.9, rank=1, model="tfidf"),
        resolver,
    )
    assert payload["full_text"] == "full passage"
    assert payload["text_resolved"] is True
    assert payload["resolution_source"] == "in_memory"
