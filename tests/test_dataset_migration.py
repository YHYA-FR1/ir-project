"""Tests for dataset migration helpers and legacy artifact isolation."""

from __future__ import annotations

import json
from pathlib import Path

import config
from dataset.migration import (
    legacy_dataset_names,
    purge_index_caches_for_dataset,
    purge_result_artifacts_for_datasets,
)


def test_legacy_dataset_names_include_beir_nq() -> None:
    assert "beir/nq" in legacy_dataset_names()
    assert "beir/scifact" in legacy_dataset_names()


def test_purge_index_caches_removes_dataset_slug_tree(tmp_path: Path, monkeypatch) -> None:
    slug = "beir_nq"
    tfidf_root = tmp_path / "tfidf"
    cache_dir = tfidf_root / slug / "abc123"
    cache_dir.mkdir(parents=True)
    (cache_dir / "metadata.json").write_text("{}", encoding="utf-8")

    monkeypatch.setattr(config, "TFIDF_MODEL_DIR", tfidf_root)
    monkeypatch.setattr(config, "BM25_MODEL_DIR", tmp_path / "bm25")
    monkeypatch.setattr(config, "EMBEDDINGS_MODEL_DIR", tmp_path / "embeddings")
    monkeypatch.setattr(config, "MODELS_CACHE_DIR", tmp_path / "cache")

    removed = purge_index_caches_for_dataset("beir/nq")
    assert removed
    assert not cache_dir.exists()


def test_purge_result_artifacts_matches_dataset_metadata(tmp_path: Path, monkeypatch) -> None:
    metrics_dir = tmp_path / "metrics"
    metrics_dir.mkdir()
    artifact = metrics_dir / "benchmark.json"
    artifact.write_text(
        json.dumps({"metadata": {"dataset_name": "beir/nq"}}),
        encoding="utf-8",
    )
    untouched = metrics_dir / "other.json"
    untouched.write_text(
        json.dumps({"metadata": {"dataset_name": config.DATASET_NAME}}),
        encoding="utf-8",
    )

    monkeypatch.setattr(config, "METRICS_DIR", metrics_dir)
    monkeypatch.setattr(config, "RUNS_DIR", tmp_path / "runs")
    monkeypatch.setattr(config, "PLOTS_DIR", tmp_path / "plots")

    removed = purge_result_artifacts_for_datasets(("beir/nq",))
    assert artifact in removed
    assert untouched.exists()
