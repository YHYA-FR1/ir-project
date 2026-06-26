"""Index persistence helpers with metadata validation and safe fallback."""

from __future__ import annotations

import hashlib
import json
import shutil
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any, Literal

import config
from indexing.artifact_io import (
    artifact_exists,
    compressed_pickle_name,
    verify_artifact_manifest,
)
from indexing.bm25_index import BM25_ARTIFACT_STEM
from indexing.tfidf_index import TFIDF_ARTIFACT_STEM, TFIDF_VECTORIZER_FINGERPRINT
from utils.schemas import Document

METADATA_FILENAME = "metadata.json"
CacheStartMode = Literal["cold", "warm"]

EMBEDDING_POOLING_STRATEGY = "sentence_transformer_mean"

# Search-time flags — must not affect component index cache identity.
QUERY_RUNTIME_FIELDS: frozenset[str] = frozenset(
    {
        "enable_prf",
        "hybrid_mode",
        "hybrid_fusion",
        "hybrid_candidate_factor",
        "hybrid_rrf_k",
    }
)

# Backward-compatible alias used in docs and tests.
HYBRID_RUNTIME_FIELDS: frozenset[str] = frozenset(
    {
        "hybrid_mode",
        "hybrid_fusion",
        "hybrid_candidate_factor",
        "hybrid_rrf_k",
    }
)

_COMPONENT_INDEX_MODELS: frozenset[str] = frozenset(
    {
        config.MODEL_NAMES["tfidf"],
        config.MODEL_NAMES["bm25"],
        config.MODEL_NAMES["embedding"],
    }
)


def is_component_index_model(model: str) -> bool:
    """Return True for persisted indexes whose bytes are independent of hybrid mode."""
    return model in _COMPONENT_INDEX_MODELS


def canonical_index_cache_key(key: IndexCacheKey) -> IndexCacheKey:
    """Strip query-time runtime flags from component index cache keys."""
    if not is_component_index_model(key.model):
        return key
    return replace(
        key,
        enable_prf=False,
        hybrid_mode=None,
        hybrid_fusion=None,
        hybrid_candidate_factor=None,
        hybrid_rrf_k=None,
        identity_hash=None,
    )


def index_identity_metadata(metadata: dict[str, Any]) -> dict[str, Any]:
    """Metadata fields that describe index bytes (excludes hybrid search-time flags)."""
    cleaned = {key: metadata[key] for key in sorted(metadata.keys()) if key != "identity_hash"}
    for field in QUERY_RUNTIME_FIELDS:
        cleaned.pop(field, None)
    return cleaned


def metadata_index_identity_matches(stored: dict[str, Any], key: IndexCacheKey) -> bool:
    """Compare on-disk metadata to a key ignoring hybrid runtime-only fields."""
    expected = index_identity_metadata(canonical_index_cache_key(key).to_metadata())
    return index_identity_metadata(stored) == expected


@dataclass(frozen=True)
class IndexCacheKey:
    """Identity for a persisted lexical or dense index artifact."""

    model: str
    dataset_name: str
    dataset_split: str
    corpus_fingerprint: str
    lexical_profile: str
    doc_count: int
    cache_version: int = config.INDEX_CACHE_VERSION
    embedding_profile: str | None = None
    preprocessing_mode: str | None = None
    tfidf_vectorizer_fingerprint: str | None = None
    bm25_k1: float | None = None
    bm25_b: float | None = None
    embedding_model_name: str | None = None
    embedding_pooling: str | None = None
    enable_prf: bool = False
    hybrid_mode: str | None = None
    hybrid_fusion: str | None = None
    hybrid_candidate_factor: int | None = None
    hybrid_rrf_k: int | None = None
    identity_hash: str | None = None

    def to_metadata(self) -> dict[str, Any]:
        payload = asdict(self)
        if payload.get("identity_hash") is None:
            payload["identity_hash"] = compute_identity_hash(payload)
        return payload


def corpus_fingerprint(documents: list[Document]) -> str:
    """Stable hash for the active document slice (id + length + prefix)."""
    parts: list[str] = []
    for doc in documents:
        prefix = doc.text[:64].replace("|", " ")
        parts.append(f"{doc.doc_id}:{len(doc.text)}:{prefix}")
    digest = hashlib.sha256("|".join(parts).encode("utf-8")).hexdigest()
    return digest[:32]


def compute_identity_hash(metadata: dict[str, Any]) -> str:
    """Deterministic hash over all cache-key fields that affect correctness."""
    normalized = {
        key: metadata[key]
        for key in sorted(metadata.keys())
        if key != "identity_hash"
    }
    payload = json.dumps(normalized, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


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
    canonical = canonical_index_cache_key(key)
    metadata = canonical.to_metadata()
    identity = metadata["identity_hash"]
    return cache_root_for_model(canonical.model) / _dataset_slug(canonical.dataset_name) / identity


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
    if is_component_index_model(key.model):
        return metadata_index_identity_matches(stored, key)
    expected = key.to_metadata()
    return stored == expected


def _artifacts_present(cache_path: Path, model: str) -> bool:
    if model == config.MODEL_NAMES["tfidf"]:
        return artifact_exists(cache_path, stem=TFIDF_ARTIFACT_STEM)
    if model == config.MODEL_NAMES["bm25"]:
        return artifact_exists(cache_path, stem=BM25_ARTIFACT_STEM)
    if model == config.MODEL_NAMES["embedding"]:
        return (cache_path / "vectors.npz").is_file() and (
            cache_path / "embedding_meta.json"
        ).is_file()
    return False


def find_compatible_cache_path(key: IndexCacheKey) -> Path | None:
    """Locate a valid on-disk cache for *key*, including legacy hybrid-tagged entries."""
    canonical = canonical_index_cache_key(key)
    primary = cache_path_for_key(canonical)
    if cache_is_valid(primary, canonical):
        return primary

    root = cache_root_for_model(canonical.model) / _dataset_slug(canonical.dataset_name)
    if not root.is_dir():
        return None

    for entry in sorted(root.iterdir()):
        if not entry.is_dir():
            continue
        stored = read_metadata(entry)
        if stored is None:
            continue
        if not metadata_index_identity_matches(stored, canonical):
            continue
        if not verify_artifact_manifest(entry):
            continue
        if not _artifacts_present(entry, canonical.model):
            continue
        return entry
    return None


def validate_cache_fingerprint(
    cache_key: IndexCacheKey,
    runtime_cfg: Any | None = None,
) -> None:
    """Assert cache key fields align with runtime configuration (debug guard)."""
    metadata = cache_key.to_metadata()
    required = (
        "model",
        "dataset_name",
        "dataset_split",
        "corpus_fingerprint",
        "lexical_profile",
        "doc_count",
        "cache_version",
    )
    for field in required:
        if field not in metadata:
            raise ValueError(f"Cache fingerprint missing required field {field!r}")

    if metadata.get("cache_version") != config.INDEX_CACHE_VERSION:
        raise ValueError(
            f"Cache version mismatch: key={metadata.get('cache_version')} "
            f"expected={config.INDEX_CACHE_VERSION}"
        )

    if metadata.get("identity_hash") != compute_identity_hash(metadata):
        raise ValueError("Cache identity_hash does not match metadata payload")

    if runtime_cfg is None:
        return

    if metadata.get("dataset_name") != getattr(runtime_cfg, "dataset_name", None):
        raise ValueError("Cache dataset_name does not match runtime configuration")

    if not is_component_index_model(cache_key.model):
        if metadata.get("enable_prf") != bool(getattr(runtime_cfg, "enable_prf", False)):
            raise ValueError("Cache enable_prf flag does not match runtime configuration")

    if cache_key.model in (config.MODEL_NAMES["bm25"],):
        if metadata.get("bm25_k1") != getattr(runtime_cfg, "bm25_k1", None):
            raise ValueError("Cache bm25_k1 does not match runtime configuration")
        if metadata.get("bm25_b") != getattr(runtime_cfg, "bm25_b", None):
            raise ValueError("Cache bm25_b does not match runtime configuration")

    if cache_key.model == config.MODEL_NAMES["hybrid"]:
        for attr in ("hybrid_mode", "hybrid_fusion", "hybrid_candidate_factor", "hybrid_rrf_k"):
            if metadata.get(attr) != getattr(runtime_cfg, attr, None):
                raise ValueError(f"Cache {attr} does not match runtime configuration")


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
    return _artifacts_present(cache_path, key.model)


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
    if find_compatible_cache_path(key) is not None:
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
