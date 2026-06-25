"""Retriever-level index cache load/save with rebuild fallback."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

import config
from indexing.artifact_io import write_artifact_manifest
from indexing.bm25_index import BM25Index
from indexing.index_cache import (
    IndexCacheKey,
    artifact_files_for_model,
    cache_path_for_key,
    corpus_fingerprint,
    invalidate_cache,
    resolve_cache_start_mode,
    write_metadata,
)
from indexing.tfidf_index import TfidfIndex
from preprocessing.preprocessing_manager import PreprocessingManager
from utils.schemas import Document

LogFn = Callable[[str], None] | None


def _noop_log(_message: str) -> None:
    return None


def _resolve_log(log: LogFn) -> Callable[[str], None]:
    return log if log is not None else _noop_log


def _persist_cache_entry(
    cache_path: Path,
    key: IndexCacheKey,
    *,
    logger: Callable[[str], None],
    label: str,
) -> None:
    cache_path.mkdir(parents=True, exist_ok=True)
    write_metadata(cache_path, key)
    write_artifact_manifest(cache_path, artifact_files_for_model(cache_path, key.model))
    logger(f"   Cold start: saved {label} cache to {cache_path}")


def make_cache_key(
    *,
    model: str,
    dataset_name: str,
    documents: list[Document],
    preprocessing: PreprocessingManager,
    bm25_k1: float | None = None,
    bm25_b: float | None = None,
    embedding_model_name: str | None = None,
) -> IndexCacheKey:
    fingerprint = corpus_fingerprint(documents)
    if model == config.MODEL_NAMES["embedding"]:
        return IndexCacheKey(
            model=model,
            dataset_name=dataset_name,
            corpus_fingerprint=fingerprint,
            lexical_profile=preprocessing.embedding.profile_name,
            embedding_profile=preprocessing.embedding.profile_name,
            doc_count=len(documents),
            embedding_model_name=embedding_model_name or config.EMBEDDING_MODEL_NAME,
        )
    return IndexCacheKey(
        model=model,
        dataset_name=dataset_name,
        corpus_fingerprint=fingerprint,
        lexical_profile=preprocessing.lexical.profile_name,
        doc_count=len(documents),
        bm25_k1=bm25_k1,
        bm25_b=bm25_b,
    )


def build_tfidf_retriever(
    documents: list[Document],
    preprocessing: PreprocessingManager,
    *,
    dataset_name: str | None,
    use_cache: bool,
    invalidate_cache_flag: bool,
    log: LogFn = None,
    telemetry: dict[str, str] | None = None,
) -> Any:
    from retrieval.tfidf_retriever import TfidfRetriever

    logger = _resolve_log(log)
    profile = preprocessing.lexical
    key: IndexCacheKey | None = None
    cache_path: Path | None = None

    if dataset_name and use_cache:
        key = make_cache_key(
            model=config.MODEL_NAMES["tfidf"],
            dataset_name=dataset_name,
            documents=documents,
            preprocessing=preprocessing,
        )
        cache_path = cache_path_for_key(key)
        if invalidate_cache_flag:
            invalidate_cache(cache_path)
        elif resolve_cache_start_mode(
            cache_path,
            key,
            use_cache=use_cache,
            invalidate=invalidate_cache_flag,
        ) == "warm":
            index = TfidfIndex()
            index.load(cache_path)
            logger(f"   Warm start: loaded TF-IDF index from {cache_path}")
            if telemetry is not None:
                telemetry["cache_mode"] = "warm"
            return TfidfRetriever(index=index, text_profile=profile)

    if telemetry is not None:
        telemetry["cache_mode"] = "cold"
    tokenized = [profile.process_document(doc.text) for doc in documents]
    retriever = TfidfRetriever(text_profile=profile)
    retriever.fit(documents, tokenized)

    if dataset_name and use_cache and key is not None and cache_path is not None:
        retriever.index.save(cache_path)
        _persist_cache_entry(cache_path, key, logger=logger, label="TF-IDF")

    return retriever


def build_bm25_retriever(
    documents: list[Document],
    preprocessing: PreprocessingManager,
    *,
    dataset_name: str | None,
    use_cache: bool,
    invalidate_cache_flag: bool,
    k1: float,
    b: float,
    log: LogFn = None,
    telemetry: dict[str, str] | None = None,
) -> Any:
    from retrieval.bm25_retriever import BM25Retriever

    logger = _resolve_log(log)
    profile = preprocessing.lexical
    key: IndexCacheKey | None = None
    cache_path: Path | None = None

    if dataset_name and use_cache:
        key = make_cache_key(
            model=config.MODEL_NAMES["bm25"],
            dataset_name=dataset_name,
            documents=documents,
            preprocessing=preprocessing,
            bm25_k1=k1,
            bm25_b=b,
        )
        cache_path = cache_path_for_key(key)
        if invalidate_cache_flag:
            invalidate_cache(cache_path)
        elif resolve_cache_start_mode(
            cache_path,
            key,
            use_cache=use_cache,
            invalidate=invalidate_cache_flag,
        ) == "warm":
            loaded_index = BM25Index(k1=k1, b=b)
            loaded_index.load(cache_path)
            logger(f"   Warm start: loaded BM25 index from {cache_path}")
            if telemetry is not None:
                telemetry["cache_mode"] = "warm"
            return BM25Retriever(
                documents,
                text_profile=profile,
                index=loaded_index,
                k1=k1,
                b=b,
            )

    if telemetry is not None:
        telemetry["cache_mode"] = "cold"
    retriever = BM25Retriever(documents, text_profile=profile, k1=k1, b=b)

    if dataset_name and use_cache and key is not None and cache_path is not None:
        retriever._index.save(cache_path)
        _persist_cache_entry(cache_path, key, logger=logger, label="BM25")

    return retriever


def build_embedding_retriever(
    documents: list[Document],
    preprocessing: PreprocessingManager,
    *,
    dataset_name: str | None,
    use_cache: bool,
    invalidate_cache_flag: bool,
    embedding_model_name: str | None = None,
    log: LogFn = None,
    telemetry: dict[str, str] | None = None,
) -> Any:
    from retrieval.embedding_retriever import EmbeddingRetriever

    logger = _resolve_log(log)
    profile = preprocessing.embedding
    model_name = embedding_model_name or config.EMBEDDING_MODEL_NAME
    key: IndexCacheKey | None = None
    cache_path: Path | None = None

    if dataset_name and use_cache:
        key = make_cache_key(
            model=config.MODEL_NAMES["embedding"],
            dataset_name=dataset_name,
            documents=documents,
            preprocessing=preprocessing,
            embedding_model_name=model_name,
        )
        cache_path = cache_path_for_key(key)
        if invalidate_cache_flag:
            invalidate_cache(cache_path)
        elif resolve_cache_start_mode(
            cache_path,
            key,
            use_cache=use_cache,
            invalidate=invalidate_cache_flag,
        ) == "warm":
            loaded = EmbeddingRetriever.load_cached(
                documents,
                cache_path,
                text_profile=profile,
                model_name=model_name,
            )
            if loaded is not None:
                logger(f"   Warm start: loaded embedding vectors from {cache_path}")
                if telemetry is not None:
                    telemetry["cache_mode"] = "warm"
                return loaded

    if telemetry is not None:
        telemetry["cache_mode"] = "cold"
    retriever = EmbeddingRetriever(
        documents,
        text_profile=profile,
        model_name=model_name,
    )

    if dataset_name and use_cache and key is not None and cache_path is not None:
        cache_path.mkdir(parents=True, exist_ok=True)
        retriever.save(cache_path)
        _persist_cache_entry(cache_path, key, logger=logger, label="embedding")

    return retriever
