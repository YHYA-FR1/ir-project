"""Tests for BM25Index."""

from __future__ import annotations

from pathlib import Path

import pytest

from indexing.bm25_index import BM25Index


def test_build_and_get_scores(mock_documents, mock_tokenized_docs) -> None:
    index = BM25Index()
    index.build(mock_documents, mock_tokenized_docs)

    scores = index.get_scores(["python"])
    assert set(scores.keys()) == {doc.doc_id for doc in mock_documents}
    assert all(isinstance(score, float) for score in scores.values())
    assert scores["doc_python"] > scores["doc_java"]


def test_unique_term_ranks_target_document_first(mock_documents, mock_tokenized_docs) -> None:
    index = BM25Index()
    index.build(mock_documents, mock_tokenized_docs)

    scores = index.get_scores(["basketball"])
    ranked = sorted(scores.items(), key=lambda item: (-item[1], item[0]))
    assert ranked[0][0] == "doc_basketball"


def test_save_and_load_round_trip(
    mock_documents,
    mock_tokenized_docs,
    tmp_path: Path,
) -> None:
    index = BM25Index()
    index.build(mock_documents, mock_tokenized_docs)
    original_scores = index.get_scores(["python"])

    save_path = tmp_path / "bm25.pkl"
    index.save(save_path)

    loaded = BM25Index()
    loaded.load(save_path)
    loaded_scores = loaded.get_scores(["python"])

    assert loaded_scores == original_scores


def test_build_rejects_mismatched_lengths(mock_documents) -> None:
    index = BM25Index()
    with pytest.raises(ValueError, match="same length"):
        index.build(mock_documents, [["only", "one"]])
