"""Tests for on-disk index cache persistence."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

import config
from indexing.bm25_index import BM25Index
from indexing.index_cache import (
    IndexCacheKey,
    cache_is_valid,
    cache_path_for_key,
    corpus_fingerprint,
    invalidate_cache,
    metadata_matches,
    write_metadata,
)
from indexing.retriever_cache import build_bm25_retriever, build_tfidf_retriever
from indexing.tfidf_index import TfidfIndex
from preprocessing.preprocessing_manager import create_preprocessing_manager
from retrieval.embedding_retriever import EmbeddingRetriever
from utils.schemas import Document


def test_corpus_fingerprint_is_stable(mock_documents) -> None:
    first = corpus_fingerprint(mock_documents)
    second = corpus_fingerprint(mock_documents)
    assert first == second
    assert len(first) == 16


def test_tfidf_index_save_load_roundtrip(
    mock_documents,
    mock_tokenized_docs,
    tmp_path: Path,
) -> None:
    index = TfidfIndex()
    index.build(mock_documents, mock_tokenized_docs)
    scores_before = index.transform_query(["python"])

    index.save(tmp_path)
    loaded = TfidfIndex()
    loaded.load(tmp_path)

    scores_after = loaded.transform_query(["python"])
    assert np.allclose(
        scores_before.toarray(),
        scores_after.toarray(),
    )


def test_embedding_retriever_save_load_roundtrip(
    mock_documents,
    fake_encoder,
    tmp_path: Path,
) -> None:
    from preprocessing.preprocessing_manager import EmbeddingLightProfile
    from preprocessing.text_preprocessor import EmbeddingTextPreparer

    profile = EmbeddingLightProfile(EmbeddingTextPreparer())
    original = EmbeddingRetriever(
        mock_documents,
        encoder=fake_encoder,
        text_profile=profile,
    )
    before = original.search("python programming", top_k=3)

    original.save(tmp_path)
    loaded = EmbeddingRetriever.load_cached(
        mock_documents,
        tmp_path,
        text_profile=profile,
        model_name=config.EMBEDDING_MODEL_NAME,
        encoder=fake_encoder,
    )
    assert loaded is not None
    after = loaded.search("python programming", top_k=3)
    assert [result.doc_id for result in before] == [result.doc_id for result in after]
    assert [result.score for result in before] == [result.score for result in after]


def test_build_tfidf_retriever_uses_cache_on_second_build(
    mock_documents,
    tmp_path: Path,
    monkeypatch: Any,
) -> None:
    monkeypatch.setattr(config, "TFIDF_MODEL_DIR", tmp_path / "tfidf")
    preprocessing = create_preprocessing_manager("integrated")

    first = build_tfidf_retriever(
        mock_documents,
        preprocessing,
        dataset_name="beir/nq",
        use_cache=True,
        invalidate_cache_flag=False,
    )
    first_results = first.search("python", top_k=3)

    second = build_tfidf_retriever(
        mock_documents,
        preprocessing,
        dataset_name="beir/nq",
        use_cache=True,
        invalidate_cache_flag=False,
    )
    second_results = second.search("python", top_k=3)

    assert [r.doc_id for r in first_results] == [r.doc_id for r in second_results]
    assert [r.score for r in first_results] == [r.score for r in second_results]

    key = IndexCacheKey(
        model=config.MODEL_NAMES["tfidf"],
        dataset_name="beir/nq",
        corpus_fingerprint=corpus_fingerprint(mock_documents),
        lexical_profile=preprocessing.lexical.profile_name,
        doc_count=len(mock_documents),
    )
    cache_path = cache_path_for_key(key)
    assert cache_is_valid(cache_path, key)


def test_build_bm25_retriever_rebuilds_when_cache_missing(
    mock_documents,
    tmp_path: Path,
    monkeypatch: Any,
) -> None:
    monkeypatch.setattr(config, "BM25_MODEL_DIR", tmp_path / "bm25")
    preprocessing = create_preprocessing_manager("integrated")

    retriever = build_bm25_retriever(
        mock_documents,
        preprocessing,
        dataset_name="beir/nq",
        use_cache=True,
        invalidate_cache_flag=False,
        k1=1.5,
        b=0.75,
    )
    results = retriever.search("python", top_k=2)
    assert results


def test_invalidate_cache_forces_rebuild(
    mock_documents,
    tmp_path: Path,
    monkeypatch: Any,
) -> None:
    monkeypatch.setattr(config, "BM25_MODEL_DIR", tmp_path / "bm25")
    preprocessing = create_preprocessing_manager("integrated")

    build_bm25_retriever(
        mock_documents,
        preprocessing,
        dataset_name="beir/nq",
        use_cache=True,
        invalidate_cache_flag=False,
        k1=1.5,
        b=0.75,
    )
    key = IndexCacheKey(
        model=config.MODEL_NAMES["bm25"],
        dataset_name="beir/nq",
        corpus_fingerprint=corpus_fingerprint(mock_documents),
        lexical_profile=preprocessing.lexical.profile_name,
        doc_count=len(mock_documents),
        bm25_k1=1.5,
        bm25_b=0.75,
    )
    cache_path = cache_path_for_key(key)
    assert cache_is_valid(cache_path, key)

    invalidate_cache(cache_path)
    assert not cache_path.exists()

    build_bm25_retriever(
        mock_documents,
        preprocessing,
        dataset_name="beir/nq",
        use_cache=True,
        invalidate_cache_flag=False,
        k1=1.5,
        b=0.75,
    )
    assert cache_is_valid(cache_path, key)


def test_metadata_mismatch_rejects_stale_cache(tmp_path: Path) -> None:
    key = IndexCacheKey(
        model=config.MODEL_NAMES["bm25"],
        dataset_name="beir/nq",
        corpus_fingerprint="abc",
        lexical_profile="lexical_full",
        doc_count=3,
        bm25_k1=1.5,
        bm25_b=0.75,
    )
    cache_path = tmp_path / "entry"
    write_metadata(cache_path, key)
    stale = IndexCacheKey(
        model=config.MODEL_NAMES["bm25"],
        dataset_name="beir/nq",
        corpus_fingerprint="xyz",
        lexical_profile="lexical_full",
        doc_count=3,
        bm25_k1=1.5,
        bm25_b=0.75,
    )
    assert metadata_matches(cache_path, key)
    assert not metadata_matches(cache_path, stale)
