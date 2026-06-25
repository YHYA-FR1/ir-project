"""One-time purge of dataset-specific artifacts after changing DATASET_NAME."""

from __future__ import annotations

import json
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import config
from indexing.index_cache import _dataset_slug


@dataclass(frozen=True)
class PurgeReport:
    """Summary of legacy dataset artifact removal."""

    legacy_datasets: tuple[str, ...]
    removed_index_cache_dirs: tuple[str, ...] = ()
    removed_result_files: tuple[str, ...] = ()
    removed_data_cache_files: tuple[str, ...] = ()
    purged_document_rows: dict[str, int] = field(default_factory=dict)
    errors: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "legacy_datasets": list(self.legacy_datasets),
            "removed_index_cache_dirs": list(self.removed_index_cache_dirs),
            "removed_result_files": list(self.removed_result_files),
            "removed_data_cache_files": list(self.removed_data_cache_files),
            "purged_document_rows": dict(self.purged_document_rows),
            "errors": list(self.errors),
        }


def legacy_dataset_names() -> tuple[str, ...]:
    """Return configured legacy dataset identifiers safe to purge."""
    return tuple(config.LEGACY_DATASET_NAMES)


def index_cache_dir_for_dataset(dataset_name: str) -> Path:
    """Resolve the on-disk cache root for one dataset under all model dirs."""
    slug = _dataset_slug(dataset_name)
    return config.MODELS_DIR / slug


def purge_index_caches_for_dataset(dataset_name: str) -> list[Path]:
    """Remove TF-IDF, BM25, and embedding cache trees for a dataset."""
    slug = _dataset_slug(dataset_name)
    removed: list[Path] = []
    for root in (
        config.TFIDF_MODEL_DIR,
        config.BM25_MODEL_DIR,
        config.EMBEDDINGS_MODEL_DIR,
        config.MODELS_CACHE_DIR,
    ):
        target = root / slug
        if target.exists():
            shutil.rmtree(target)
            removed.append(target)
    return removed


def purge_result_artifacts_for_datasets(
    dataset_names: tuple[str, ...],
) -> list[Path]:
    """Delete evaluation/benchmark/ablation outputs tied to legacy datasets."""
    removed: list[Path] = []
    for directory in (config.METRICS_DIR, config.RUNS_DIR, config.PLOTS_DIR):
        if not directory.is_dir():
            continue
        for path in directory.rglob("*"):
            if not path.is_file():
                continue
            if _artifact_references_dataset(path, dataset_names):
                path.unlink()
                removed.append(path)
    return removed


def purge_data_cache_for_datasets(dataset_names: tuple[str, ...]) -> list[Path]:
    """Remove files under data/cache that reference legacy dataset names."""
    removed: list[Path] = []
    if not config.CACHE_DIR.is_dir():
        return removed
    for path in config.CACHE_DIR.rglob("*"):
        if not path.is_file():
            continue
        slug_hits = any(_dataset_slug(name) in path.as_posix() for name in dataset_names)
        content_hits = _artifact_references_dataset(path, dataset_names)
        if slug_hits or content_hits:
            path.unlink()
            removed.append(path)
    return removed


def purge_document_store_rows(dataset_name: str) -> int:
    """Delete PostgreSQL rows for a legacy dataset when the store is enabled."""
    if not config.DOCUMENT_STORE_ENABLED:
        return 0
    from dataset.document_store.config import DocumentStoreConfig
    from dataset.document_store.repository import PostgreSQLDocumentStore

    store = PostgreSQLDocumentStore(DocumentStoreConfig.from_project_config())
    try:
        return store.purge_dataset(dataset_name)
    finally:
        store.close()


def purge_legacy_dataset_artifacts(
    *,
    legacy_datasets: tuple[str, ...] | None = None,
    purge_document_store: bool = True,
) -> PurgeReport:
    """Remove on-disk caches and evaluation artifacts for superseded datasets."""
    names = legacy_datasets or legacy_dataset_names()
    removed_cache_dirs: list[str] = []
    removed_results: list[str] = []
    removed_data_cache: list[str] = []
    purged_rows: dict[str, int] = {}
    errors: list[str] = []

    for name in names:
        for path in purge_index_caches_for_dataset(name):
            removed_cache_dirs.append(str(path))

    for path in purge_result_artifacts_for_datasets(names):
        removed_results.append(str(path))

    for path in purge_data_cache_for_datasets(names):
        removed_data_cache.append(str(path))

    if purge_document_store:
        for name in names:
            try:
                purged_rows[name] = purge_document_store_rows(name)
            except Exception as exc:
                errors.append(f"document store purge for {name!r}: {exc}")

    return PurgeReport(
        legacy_datasets=names,
        removed_index_cache_dirs=tuple(removed_cache_dirs),
        removed_result_files=tuple(removed_results),
        removed_data_cache_files=tuple(removed_data_cache),
        purged_document_rows=purged_rows,
        errors=tuple(errors),
    )


def legacy_index_cache_exists(dataset_name: str) -> bool:
    """Return True when any on-disk index cache remains for a dataset."""
    slug = _dataset_slug(dataset_name)
    for root in (
        config.TFIDF_MODEL_DIR,
        config.BM25_MODEL_DIR,
        config.EMBEDDINGS_MODEL_DIR,
    ):
        if (root / slug).exists():
            return True
    return False


def _artifact_references_dataset(path: Path, dataset_names: tuple[str, ...]) -> bool:
    if any(name.replace("/", "_") in path.name for name in dataset_names):
        return True
    if any(name in path.as_posix() for name in dataset_names):
        return True
    if path.suffix.lower() not in {".json", ".csv", ".md", ".txt"}:
        return False
    try:
        text = path.read_text(encoding="utf-8")
    except OSError:
        return False
    if any(name in text for name in dataset_names):
        return True
    if path.suffix.lower() == ".json":
        try:
            payload = json.loads(text)
        except json.JSONDecodeError:
            return False
        return _json_references_dataset(payload, dataset_names)
    return False


def _json_references_dataset(payload: Any, dataset_names: tuple[str, ...]) -> bool:
    if isinstance(payload, dict):
        for key, value in payload.items():
            if key == "dataset_name" and isinstance(value, str) and value in dataset_names:
                return True
            if _json_references_dataset(value, dataset_names):
                return True
    elif isinstance(payload, list):
        return any(_json_references_dataset(item, dataset_names) for item in payload)
    return False
