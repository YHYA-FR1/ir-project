"""Tests for collision-safe cache fingerprinting."""

from __future__ import annotations

import config
from indexing.index_cache import (
    cache_path_for_key,
    compute_identity_hash,
    metadata_matches,
    validate_cache_fingerprint,
)
from indexing.retriever_cache import make_cache_key
from preprocessing.preprocessing_manager import create_preprocessing_manager
from runtime.runtime_mode import RuntimeConfig
from utils.schemas import Document


def test_cache_key_changes_when_dataset_changes(mock_documents) -> None:
    preprocessing = create_preprocessing_manager("integrated")
    first = make_cache_key(
        model=config.MODEL_NAMES["tfidf"],
        dataset_name=config.DATASET_NAME,
        documents=mock_documents,
        preprocessing=preprocessing,
    )
    second = make_cache_key(
        model=config.MODEL_NAMES["tfidf"],
        dataset_name="other/unsupported-dataset",
        documents=mock_documents,
        preprocessing=preprocessing,
    )
    assert first.to_metadata()["identity_hash"] != second.to_metadata()["identity_hash"]
    assert cache_path_for_key(first) != cache_path_for_key(second)


def test_cache_key_changes_when_preprocessing_profile_changes(mock_documents) -> None:
    integrated = create_preprocessing_manager("integrated")
    stub = create_preprocessing_manager("stub")
    first = make_cache_key(
        model=config.MODEL_NAMES["tfidf"],
        dataset_name=config.DATASET_NAME,
        documents=mock_documents,
        preprocessing=integrated,
        preprocessing_mode="integrated",
    )
    second = make_cache_key(
        model=config.MODEL_NAMES["tfidf"],
        dataset_name=config.DATASET_NAME,
        documents=mock_documents,
        preprocessing=stub,
        preprocessing_mode="stub",
    )
    assert first.lexical_profile != second.lexical_profile
    assert first.to_metadata()["identity_hash"] != second.to_metadata()["identity_hash"]


def test_hybrid_runtime_flags_do_not_change_component_index_keys(mock_documents) -> None:
    """Hybrid serial/parallel are search-time only — BM25 cache identity is shared."""
    preprocessing = create_preprocessing_manager("integrated")
    parallel = make_cache_key(
        model=config.MODEL_NAMES["bm25"],
        dataset_name=config.DATASET_NAME,
        documents=mock_documents,
        preprocessing=preprocessing,
        bm25_k1=1.5,
        bm25_b=0.75,
        hybrid_mode="parallel",
        hybrid_fusion="rrf",
    )
    serial = make_cache_key(
        model=config.MODEL_NAMES["bm25"],
        dataset_name=config.DATASET_NAME,
        documents=mock_documents,
        preprocessing=preprocessing,
        bm25_k1=1.5,
        bm25_b=0.75,
        hybrid_mode="serial",
        hybrid_fusion="weighted",
    )
    assert parallel.to_metadata()["identity_hash"] == serial.to_metadata()["identity_hash"]


def test_validate_cache_fingerprint_matches_runtime_config(mock_documents) -> None:
    preprocessing = create_preprocessing_manager("integrated")
    runtime_cfg = RuntimeConfig(
        mode="integrated",
        model=config.MODEL_NAMES["bm25"],
        dataset_name=config.DATASET_NAME,
        bm25_k1=1.8,
        bm25_b=0.6,
        enable_prf=True,
    )
    key = make_cache_key(
        model=config.MODEL_NAMES["bm25"],
        dataset_name=config.DATASET_NAME,
        documents=mock_documents,
        preprocessing=preprocessing,
        bm25_k1=1.8,
        bm25_b=0.6,
        runtime_cfg=runtime_cfg,
    )
    validate_cache_fingerprint(key, runtime_cfg)


def test_identity_hash_is_stable_for_same_metadata() -> None:
    metadata = {
        "model": "tfidf",
        "dataset_name": config.DATASET_NAME,
        "dataset_split": "test",
        "corpus_fingerprint": "abc",
        "lexical_profile": "lexical_full",
        "doc_count": 3,
        "cache_version": config.INDEX_CACHE_VERSION,
    }
    first = compute_identity_hash(metadata)
    second = compute_identity_hash(metadata)
    assert first == second
