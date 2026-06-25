"""Compressed artifact I/O and integrity helpers for on-disk index caches."""

from __future__ import annotations

import gzip
import hashlib
import json
import pickle
from pathlib import Path
from typing import Any

import config

ARTIFACT_MANIFEST_FILENAME = "artifacts.json"
COMPRESSION_GZIP = "gzip"
LEGACY_UNCOMPRESSED = "none"


def compressed_pickle_name(stem: str) -> str:
    """Return the canonical compressed filename for a pickle artifact stem."""
    return f"{stem}.pkl.gz"


def legacy_pickle_name(stem: str) -> str:
    """Return the legacy uncompressed pickle filename."""
    return f"{stem}.pkl"


def save_compressed_pickle(
    path: Path,
    payload: Any,
    *,
    compresslevel: int | None = None,
) -> Path:
    """Persist a pickle payload with gzip compression."""
    target = _compressed_path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    level = (
        compresslevel
        if compresslevel is not None
        else config.INDEX_CACHE_COMPRESSLEVEL
    )
    with gzip.open(target, "wb", compresslevel=level) as handle:
        pickle.dump(payload, handle, protocol=pickle.HIGHEST_PROTOCOL)
    return target


def load_compressed_pickle(
    path: Path,
    *,
    legacy_path: Path | None = None,
) -> Any:
    """Load a compressed pickle, falling back to a legacy uncompressed file."""
    compressed = _compressed_path(path)
    if compressed.is_file():
        with gzip.open(compressed, "rb") as handle:
            return pickle.load(handle)

    legacy = legacy_path or _legacy_path(path)
    if legacy.is_file():
        with legacy.open("rb") as handle:
            return pickle.load(handle)

    raise FileNotFoundError(
        f"No index artifact found at {compressed} or legacy path {legacy}"
    )


def artifact_exists(path: Path, *, stem: str) -> bool:
    """Return True when either compressed or legacy artifact files exist."""
    directory = path if path.is_dir() else path.parent
    return (directory / compressed_pickle_name(stem)).is_file() or (
        directory / legacy_pickle_name(stem)
    ).is_file()


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_artifact_manifest(cache_path: Path, artifact_files: list[Path]) -> None:
    """Write checksum manifest separate from cache identity metadata."""
    cache_path.mkdir(parents=True, exist_ok=True)
    files: dict[str, str] = {}
    for artifact in artifact_files:
        if not artifact.is_file():
            continue
        relative = artifact.name
        files[relative] = file_sha256(artifact)

    payload = {
        "format_version": config.INDEX_ARTIFACT_FORMAT_VERSION,
        "compression": COMPRESSION_GZIP,
        "files": files,
    }
    manifest_path(cache_path).write_text(
        json.dumps(payload, indent=2, sort_keys=True),
        encoding="utf-8",
    )


def read_artifact_manifest(cache_path: Path) -> dict[str, Any] | None:
    path = manifest_path(cache_path)
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def verify_artifact_manifest(cache_path: Path) -> bool:
    """Verify on-disk artifact checksums when a manifest is present."""
    manifest = read_artifact_manifest(cache_path)
    if manifest is None:
        return True

    files = manifest.get("files")
    if not isinstance(files, dict):
        return False

    for relative_name, expected_digest in files.items():
        artifact_path = cache_path / str(relative_name)
        if not artifact_path.is_file():
            return False
        if file_sha256(artifact_path) != str(expected_digest):
            return False
    return True


def manifest_path(cache_path: Path) -> Path:
    return cache_path / ARTIFACT_MANIFEST_FILENAME


def _compressed_path(path: Path) -> Path:
    if path.suffix == ".gz":
        return path
    if path.suffix == ".pkl":
        return path.with_suffix(path.suffix + ".gz")
    return path.parent / compressed_pickle_name(path.stem)


def _legacy_path(path: Path) -> Path:
    if path.suffix == ".pkl":
        return path
    if path.suffix == ".gz" and path.name.endswith(".pkl.gz"):
        return path.with_suffix("").with_suffix(".pkl")
    return path.parent / legacy_pickle_name(path.stem)
