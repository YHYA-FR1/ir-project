"""Tests for on-disk index cache persistence."""

from __future__ import annotations

from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np
import pytest

import config
from indexing.artifact_io import (
    compressed_pickle_name,
    read_artifact_manifest,
    verify_artifact_manifest,
)
from indexing.bm25_index import BM25_ARTIFACT_STEM, BM25Index
from indexing.index_cache import (
    IndexCacheKey,
    cache_is_valid,
    cache_path_for_key,
    corpus_fingerprint,
    find_compatible_cache_path,
    invalidate_cache,
    metadata_matches,
    resolve_cache_start_mode,
    write_metadata,
)
from indexing.retriever_cache import (
    build_bm25_retriever,
    build_embedding_retriever,
    build_tfidf_retriever,
    make_cache_key,
)
from indexing.tfidf_index import TFIDF_ARTIFACT_STEM, TfidfIndex
from preprocessing.preprocessing_manager import create_preprocessing_manager
from retrieval.embedding_retriever import EmbeddingRetriever
from utils.schemas import Document


def test_corpus_fingerprint_is_stable(mock_documents) -> None:
    first = corpus_fingerprint(mock_documents)
    second = corpus_fingerprint(mock_documents)
    assert first == second
    assert len(first) == 32


def test_tfidf_index_save_load_roundtrip(
    mock_documents,
    mock_tokenized_docs,
    tmp_path: Path,
) -> None:
    index = TfidfIndex()
    index.build(mock_documents, mock_tokenized_docs)
    scores_before = index.transform_query(["python"])

    index.save(tmp_path)
    assert (tmp_path / compressed_pickle_name(TFIDF_ARTIFACT_STEM)).is_file()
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
        dataset_name=config.DATASET_NAME,
        use_cache=True,
        invalidate_cache_flag=False,
    )
    first_results = first.search("python", top_k=3)

    second = build_tfidf_retriever(
        mock_documents,
        preprocessing,
        dataset_name=config.DATASET_NAME,
        use_cache=True,
        invalidate_cache_flag=False,
    )
    second_results = second.search("python", top_k=3)

    assert [r.doc_id for r in first_results] == [r.doc_id for r in second_results]
    assert [r.score for r in first_results] == [r.score for r in second_results]

    key = make_cache_key(
        model=config.MODEL_NAMES["tfidf"],
        dataset_name=config.DATASET_NAME,
        documents=mock_documents,
        preprocessing=preprocessing,
    )
    cache_path = cache_path_for_key(key)
    assert cache_is_valid(cache_path, key)
    manifest = read_artifact_manifest(cache_path)
    assert manifest is not None
    assert verify_artifact_manifest(cache_path)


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
        dataset_name=config.DATASET_NAME,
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
        dataset_name=config.DATASET_NAME,
        use_cache=True,
        invalidate_cache_flag=False,
        k1=1.5,
        b=0.75,
    )
    key = make_cache_key(
        model=config.MODEL_NAMES["bm25"],
        dataset_name=config.DATASET_NAME,
        documents=mock_documents,
        preprocessing=preprocessing,
        bm25_k1=1.5,
        bm25_b=0.75,
    )
    cache_path = cache_path_for_key(key)
    assert cache_is_valid(cache_path, key)
    manifest = read_artifact_manifest(cache_path)
    assert manifest is not None
    assert verify_artifact_manifest(cache_path)

    invalidate_cache(cache_path)
    assert not cache_path.exists()

    build_bm25_retriever(
        mock_documents,
        preprocessing,
        dataset_name=config.DATASET_NAME,
        use_cache=True,
        invalidate_cache_flag=False,
        k1=1.5,
        b=0.75,
    )
    assert cache_is_valid(cache_path, key)
    manifest = read_artifact_manifest(cache_path)
    assert manifest is not None
    assert verify_artifact_manifest(cache_path)


def test_metadata_mismatch_rejects_stale_cache(tmp_path: Path) -> None:
    key = IndexCacheKey(
        model=config.MODEL_NAMES["bm25"],
        dataset_name=config.DATASET_NAME,
        dataset_split="test",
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
        dataset_name=config.DATASET_NAME,
        dataset_split="test",
        corpus_fingerprint="xyz",
        lexical_profile="lexical_full",
        doc_count=3,
        bm25_k1=1.5,
        bm25_b=0.75,
    )
    assert metadata_matches(cache_path, key)
    assert not metadata_matches(cache_path, stale)


def test_bm25_compressed_save_load_roundtrip(
    mock_documents,
    mock_tokenized_docs,
    tmp_path: Path,
) -> None:
    index = BM25Index(k1=1.5, b=0.75)
    index.build(mock_documents, mock_tokenized_docs)
    scores_before = index.get_scores(["python"])

    index.save(tmp_path)
    assert (tmp_path / compressed_pickle_name(BM25_ARTIFACT_STEM)).is_file()

    loaded = BM25Index()
    loaded.load(tmp_path)
    assert loaded.get_scores(["python"]) == scores_before


def test_legacy_uncompressed_tfidf_load_fallback(
    mock_documents,
    mock_tokenized_docs,
    tmp_path: Path,
) -> None:
    import pickle

    index = TfidfIndex()
    index.build(mock_documents, mock_tokenized_docs)
    legacy_path = tmp_path / f"{TFIDF_ARTIFACT_STEM}.pkl"
    with legacy_path.open("wb") as handle:
        pickle.dump(
            {
                "doc_ids": index.doc_ids,
                "inverted_index": index.inverted_index,
                "vocabulary": index.vocabulary,
                "document_vectors": index.document_vectors,
                "vectorizer": index._vectorizer,
            },
            handle,
        )

    loaded = TfidfIndex()
    loaded.load(tmp_path)
    assert loaded.doc_ids == index.doc_ids


def test_resolve_cache_start_mode() -> None:
    key = IndexCacheKey(
        model=config.MODEL_NAMES["tfidf"],
        dataset_name=config.DATASET_NAME,
        dataset_split="test",
        corpus_fingerprint="abc",
        lexical_profile="lexical_full",
        doc_count=3,
    )
    cache_path = Path("/nonexistent")
    assert resolve_cache_start_mode(cache_path, key, use_cache=False, invalidate=False) == "cold"
    assert resolve_cache_start_mode(cache_path, key, use_cache=True, invalidate=True) == "cold"
    assert resolve_cache_start_mode(cache_path, key, use_cache=True, invalidate=False) == "cold"


def test_warm_start_skips_tfidf_fit(
    mock_documents,
    tmp_path: Path,
    monkeypatch: Any,
) -> None:
    monkeypatch.setattr(config, "TFIDF_MODEL_DIR", tmp_path / "tfidf")
    preprocessing = create_preprocessing_manager("integrated")

    build_tfidf_retriever(
        mock_documents,
        preprocessing,
        dataset_name=config.DATASET_NAME,
        use_cache=True,
        invalidate_cache_flag=False,
    )

    with patch("retrieval.tfidf_retriever.TfidfRetriever.fit") as mock_fit:
        build_tfidf_retriever(
            mock_documents,
            preprocessing,
            dataset_name=config.DATASET_NAME,
            use_cache=True,
            invalidate_cache_flag=False,
        )
        mock_fit.assert_not_called()


def test_stale_cache_version_forces_rebuild(
    mock_documents,
    tmp_path: Path,
    monkeypatch: Any,
) -> None:
    monkeypatch.setattr(config, "TFIDF_MODEL_DIR", tmp_path / "tfidf")
    preprocessing = create_preprocessing_manager("integrated")

    build_tfidf_retriever(
        mock_documents,
        preprocessing,
        dataset_name=config.DATASET_NAME,
        use_cache=True,
        invalidate_cache_flag=False,
    )

    current_key = make_cache_key(
        model=config.MODEL_NAMES["tfidf"],
        dataset_name=config.DATASET_NAME,
        documents=mock_documents,
        preprocessing=preprocessing,
    )
    cache_path = cache_path_for_key(current_key)
    stale_key = IndexCacheKey(
        **{
            **current_key.to_metadata(),
            "cache_version": current_key.cache_version - 1,
        }
    )
    assert not cache_is_valid(cache_path, stale_key)
    assert cache_is_valid(cache_path, current_key)


def test_embedding_warm_start_reuses_vectors(
    mock_documents,
    fake_encoder,
    tmp_path: Path,
    monkeypatch: Any,
) -> None:
    monkeypatch.setattr(config, "EMBEDDINGS_MODEL_DIR", tmp_path / "embeddings")
    preprocessing = create_preprocessing_manager("integrated")

    with patch(
        "retrieval.embedding_retriever.EmbeddingRetriever._encode",
        wraps=lambda texts: np.asarray(fake_encoder(texts), dtype=float),
    ) as encode:
        first = build_embedding_retriever(
            mock_documents,
            preprocessing,
            dataset_name=config.DATASET_NAME,
            use_cache=True,
            invalidate_cache_flag=False,
        )
        first_encode_calls = encode.call_count

        second = build_embedding_retriever(
            mock_documents,
            preprocessing,
            dataset_name=config.DATASET_NAME,
            use_cache=True,
            invalidate_cache_flag=False,
        )
        assert encode.call_count == first_encode_calls
        assert first.search("python", top_k=2) == second.search("python", top_k=2)


def test_serial_hybrid_lookup_reuses_legacy_parallel_bm25_cache(
    mock_documents,
    tmp_path: Path,
    monkeypatch: Any,
) -> None:
    """Hybrid serial must warm-start from caches built under parallel hybrid tags."""
    monkeypatch.setattr(config, "BM25_MODEL_DIR", tmp_path / "bm25")
    preprocessing = create_preprocessing_manager("integrated")
    from runtime.runtime_mode import RuntimeConfig

    parallel_cfg = RuntimeConfig(
        mode="integrated",
        model=config.MODEL_NAMES["hybrid"],
        dataset_name=config.DATASET_NAME,
        hybrid_mode="parallel",
        hybrid_fusion="rrf",
    )
    build_bm25_retriever(
        mock_documents,
        preprocessing,
        dataset_name=config.DATASET_NAME,
        use_cache=True,
        invalidate_cache_flag=False,
        k1=config.BM25_PARAMS["k1"],
        b=config.BM25_PARAMS["b"],
        runtime_cfg=parallel_cfg,
    )

    serial_cfg = RuntimeConfig(
        mode="integrated",
        model=config.MODEL_NAMES["hybrid"],
        dataset_name=config.DATASET_NAME,
        hybrid_mode="serial",
        hybrid_fusion="weighted",
    )
    serial_key = make_cache_key(
        model=config.MODEL_NAMES["bm25"],
        dataset_name=config.DATASET_NAME,
        documents=mock_documents,
        preprocessing=preprocessing,
        bm25_k1=config.BM25_PARAMS["k1"],
        bm25_b=config.BM25_PARAMS["b"],
        runtime_cfg=serial_cfg,
    )
    legacy_path = find_compatible_cache_path(serial_key)
    assert legacy_path is not None

    with patch("retrieval.bm25_retriever.BM25Retriever._tokenize_documents") as mock_tok:
        telemetry: dict[str, str] = {}
        build_bm25_retriever(
            mock_documents,
            preprocessing,
            dataset_name=config.DATASET_NAME,
            use_cache=True,
            invalidate_cache_flag=False,
            k1=config.BM25_PARAMS["k1"],
            b=config.BM25_PARAMS["b"],
            runtime_cfg=serial_cfg,
            telemetry=telemetry,
        )
        mock_tok.assert_not_called()
    assert telemetry.get("cache_mode") == "warm"

