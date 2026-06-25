"""Index persistence helpers with metadata validation and safe fallback."""

from __future__ import annotations

import hashlib
import json
import shutil
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

import config
from indexing.artifact_io import (
    artifact_exists,
    compressed_pickle_name,
    verify_artifact_manifest,
)
from indexing.bm25_index import BM25_ARTIFACT_STEM
from indexing.tfidf_index import TFIDF_ARTIFACT_STEM
from utils.schemas import Document

METADATA_FILENAME = "metadata.json"
CacheStartMode = Literal["cold", "warm"]


@dataclass(frozen=True)
class IndexCacheKey:
    """Identity for a persisted lexical or dense index artifact."""

    model: str
    dataset_name: str
    corpus_fingerprint: str
    lexical_profile: str
    doc_count: int
    cache_version: int = config.INDEX_CACHE_VERSION
    embedding_profile: str | None = None
    bm25_k1: float | None = None
    bm25_b: float | None = None
    embedding_model_name: str | None = None

    def to_metadata(self) -> dict[str, Any]:
        return asdict(self)


def corpus_fingerprint(documents: list[Document]) -> str:
    """Stable short hash for the active document slice."""
    payload = "|".join(f"{doc.doc_id}:{len(doc.text)}" for doc in documents)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def _dataset_slug(dataset_name: str) -> str:
    return dataset_name.replace("/", "_").replace("\\", "_")


def cache_root_for_model(model: str) -> Path:
    """Return the configured on-disk root for a retriever model cache."""
    mapping = {
        config.MODEL_NAMES["tfidf"]: config.TFIDF_MODEL_DIR,
        config.MODEL_NAMES["bm25"]: config.BM25_MODEL_DIR,
        config.MODEL_NAMES["embedding"]: config.EMBEDDINGS_MODEL_DIR,
    }
    if model not in mapping:
        raise ValueError(f"No cache root configured for model {model!r}")
    return mapping[model]


def cache_path_for_key(key: IndexCacheKey) -> Path:
    """Resolve the directory for one cache entry under config model paths."""
    root = cache_root_for_model(key.model)
    suffix = key.corpus_fingerprint
    if key.model == config.MODEL_NAMES["bm25"]:
        suffix = f"{suffix}_k1{key.bm25_k1}_b{key.bm25_b}"
    elif key.model == config.MODEL_NAMES["embedding"]:
        model_slug = (key.embedding_model_name or config.EMBEDDING_MODEL_NAME).replace(
            "/", "_"
        )
        suffix = f"{suffix}_{model_slug}"
    return root / _dataset_slug(key.dataset_name) / suffix


def metadata_path(cache_path: Path) -> Path:
    return cache_path / METADATA_FILENAME


def write_metadata(cache_path: Path, key: IndexCacheKey) -> None:
    cache_path.mkdir(parents=True, exist_ok=True)
    metadata_path(cache_path).write_text(
        json.dumps(key.to_metadata(), indent=2, sort_keys=True),
        encoding="utf-8",
    )


def read_metadata(cache_path: Path) -> dict[str, Any] | None:
    path = metadata_path(cache_path)
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def metadata_matches(cache_path: Path, key: IndexCacheKey) -> bool:
    """Return True when on-disk metadata matches the requested cache key."""
    stored = read_metadata(cache_path)
    if stored is None:
        return False
    expected = key.to_metadata()
    return stored == expected


def invalidate_cache(cache_path: Path) -> None:
    """Remove a cache entry directory if it exists."""
    if cache_path.exists():
        shutil.rmtree(cache_path)


def cache_is_valid(cache_path: Path, key: IndexCacheKey) -> bool:
    """Check metadata, artifact manifest, and required payload files."""
    if not metadata_matches(cache_path, key):
        return False
    if not verify_artifact_manifest(cache_path):
        return False

    if key.model == config.MODEL_NAMES["tfidf"]:
        return artifact_exists(cache_path, stem=TFIDF_ARTIFACT_STEM)
    if key.model == config.MODEL_NAMES["bm25"]:
        return artifact_exists(cache_path, stem=BM25_ARTIFACT_STEM)
    if key.model == config.MODEL_NAMES["embedding"]:
        return (cache_path / "vectors.npz").is_file() and (
            cache_path / "embedding_meta.json"
        ).is_file()
    return False


def resolve_cache_start_mode(
    cache_path: Path,
    key: IndexCacheKey,
    *,
    use_cache: bool,
    invalidate: bool,
) -> CacheStartMode:
    """Return warm when a valid on-disk cache can be loaded without rebuilding."""
    if not use_cache or invalidate:
        return "cold"
    if cache_is_valid(cache_path, key):
        return "warm"
    return "cold"


def artifact_files_for_model(cache_path: Path, model: str) -> list[Path]:
    """Return persisted artifact paths for manifest checksum generation."""
    if model == config.MODEL_NAMES["tfidf"]:
        compressed = cache_path / compressed_pickle_name(TFIDF_ARTIFACT_STEM)
        return [compressed] if compressed.is_file() else []
    if model == config.MODEL_NAMES["bm25"]:
        compressed = cache_path / compressed_pickle_name(BM25_ARTIFACT_STEM)
        return [compressed] if compressed.is_file() else []
    if model == config.MODEL_NAMES["embedding"]:
        files = [cache_path / "vectors.npz", cache_path / "embedding_meta.json"]
        return [path for path in files if path.is_file()]
    return []
