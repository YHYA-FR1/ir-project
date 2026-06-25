"""Single entry point for dataset access across the project.

Only this module may call ir_datasets.load. All other modules must import
dataset access functions from here.

Design notes:
- Prefer ``iter_documents()`` / ``iter_queries()`` for large corpora (streaming).
- ``load_documents()`` / ``load_queries()`` materialize lists and support ``limit``.
- ``load_qrels()`` always loads the full qrels table — required for valid MAP/nDCG.
- ``peek_first_samples()`` is DEBUG ONLY — not for production or evaluation.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Any, Iterator, Optional

import config
from utils.schemas import Document, Qrels, Query


class DatasetLoadError(Exception):
    """Raised when the dataset cannot be loaded or accessed."""


@dataclass
class DatasetSamples:
    """Debug-only snapshot of the first dataset records (not for evaluation)."""

    document: Optional[Document] = None
    query: Optional[Query] = None
    qrel: Optional[Qrels] = None


_dataset_cache: dict[str, Any] = {}


def _resolve_dataset_name(dataset_name: Optional[str] = None) -> str:
    name = dataset_name or config.DATASET_NAME
    if name != config.DATASET_NAME:
        raise DatasetLoadError(
            f"Unsupported dataset {name!r}. "
            f"Only {config.DATASET_NAME!r} is supported."
        )
    return name


def _get_dataset(dataset_name: Optional[str] = None) -> Any:
    """Return a cached ir_datasets handle, loading lazily on first access."""
    name = _resolve_dataset_name(dataset_name)
    if name in _dataset_cache:
        return _dataset_cache[name]

    try:
        import ir_datasets
    except ImportError as exc:
        raise DatasetLoadError(
            "ir_datasets is not installed. Install dependencies with: "
            "pip install -r requirements.txt"
        ) from exc

    try:
        dataset = ir_datasets.load(name)
    except Exception as exc:
        raise DatasetLoadError(
            f"Failed to load dataset '{name}'. "
            f"Ensure the dataset is available and ir_datasets is configured. "
            f"Original error: {exc}"
        ) from exc

    _dataset_cache[name] = dataset
    return dataset


def _map_document_record(record: Any) -> Document:
    """Map a raw dataset document record to the shared Document contract."""
    return Document(
        doc_id=str(record.doc_id),
        text=str(record.text),
        title=getattr(record, "title", None),
    )


def _map_query_record(record: Any) -> Query:
    """Map a raw dataset query record to the shared Query contract."""
    return Query(
        query_id=str(record.query_id),
        text=str(record.text),
    )


def _map_qrel_record(record: Any) -> tuple[str, str, int]:
    """Map a raw qrel record to (query_id, doc_id, relevance)."""
    return (
        str(record.query_id),
        str(record.doc_id),
        int(record.relevance),
    )


def _iter_raw_documents(dataset_name: Optional[str] = None) -> Iterator[Any]:
    """Yield raw document records from the underlying dataset backend."""
    yield from _get_dataset(dataset_name).docs_iter()


def _iter_raw_queries(dataset_name: Optional[str] = None) -> Iterator[Any]:
    """Yield raw query records from the underlying dataset backend."""
    yield from _get_dataset(dataset_name).queries_iter()


def _iter_raw_qrels(dataset_name: Optional[str] = None) -> Iterator[Any]:
    """Yield raw qrel records from the underlying dataset backend."""
    yield from _get_dataset(dataset_name).qrels_iter()


def _take(iterator: Iterator[Any], limit: Optional[int]) -> Iterator[Any]:
    """Stop iteration early when limit is set (streaming-safe)."""
    if limit is None:
        yield from iterator
        return
    for index, item in enumerate(iterator):
        if index >= limit:
            break
        yield item


def load_dataset(dataset_name: Optional[str] = None) -> Any:
    """Return the cached ir_datasets handle (lazy, for low-level debugging only).

    Prefer ``iter_documents()`` / ``load_documents()`` for application code.
    """
    return _get_dataset(dataset_name)


def iter_documents(dataset_name: Optional[str] = None) -> Iterator[Document]:
    """Stream documents lazily — preferred path for large corpora and indexing."""
    for raw_doc in _iter_raw_documents(dataset_name):
        yield _map_document_record(raw_doc)


def iter_queries(dataset_name: Optional[str] = None) -> Iterator[Query]:
    """Stream queries lazily — preferred path for large query sets."""
    for raw_query in _iter_raw_queries(dataset_name):
        yield _map_query_record(raw_query)


def load_documents(
    limit: Optional[int] = None,
    dataset_name: Optional[str] = None,
) -> list[Document]:
    """Materialize documents into a list (streams internally, stops at ``limit``)."""
    return list(_take(iter_documents(dataset_name), limit))


def load_queries(
    limit: Optional[int] = None,
    dataset_name: Optional[str] = None,
) -> list[Query]:
    """Materialize queries into a list (streams internally, stops at ``limit``)."""
    return list(_take(iter_queries(dataset_name), limit))


def load_qrels(dataset_name: Optional[str] = None) -> Qrels:
    """Load the full qrels table grouped by query_id for EvaluationService.

    Always loads all relevance judgments from the dataset qrels_iter stream.
    Partial qrels produce misleading MAP and nDCG values and must not be used
    for evaluation. Do not substitute load_qrels_debug() or synthetic qrels.
    """
    qrels: Qrels = {}
    for raw_qrel in _iter_raw_qrels(dataset_name):
        query_id, doc_id, relevance = _map_qrel_record(raw_qrel)
        qrels.setdefault(query_id, {})[doc_id] = relevance
    return qrels


def load_official_query_id_set(dataset_name: Optional[str] = None) -> set[str]:
    """Return the complete set of official dataset query IDs (for leakage checks)."""
    return {query.query_id for query in iter_queries(dataset_name)}


def count_qrel_judgments(qrels: Qrels) -> int:
    """Count total (query, doc) relevance judgments in a qrels table."""
    return sum(len(doc_map) for doc_map in qrels.values())


def get_dataset_evaluation_info(dataset_name: Optional[str] = None) -> dict[str, str]:
    """Document the official evaluation split for a dataset."""
    from evaluation.integrity import get_evaluation_split_info

    name = _resolve_dataset_name(dataset_name)
    return {"dataset_name": name, **get_evaluation_split_info(name)}


def load_qrels_debug(
    limit: int = 3,
    dataset_name: Optional[str] = None,
) -> Qrels:
    """DEBUG ONLY: load a small slice of qrels for console inspection.

    Do not use for EvaluationService — partial qrels invalidate MAP/nDCG.
    """
    warnings.warn(
        "load_qrels_debug() returns partial qrels and must not be used for "
        "evaluation. Use load_qrels() for metric computation.",
        stacklevel=2,
    )
    qrels: Qrels = {}
    for index, raw_qrel in enumerate(_iter_raw_qrels(dataset_name)):
        if index >= limit:
            break
        query_id, doc_id, relevance = _map_qrel_record(raw_qrel)
        qrels.setdefault(query_id, {})[doc_id] = relevance
    return qrels


def peek_first_samples(dataset_name: Optional[str] = None) -> DatasetSamples:
    """DEBUG ONLY: return the first document/query/qrel for sanity-check traces.

    Not a production data source. Do not feed these qrels into EvaluationService.
    """
    try:
        _get_dataset(dataset_name)
    except DatasetLoadError:
        return DatasetSamples()

    document: Optional[Document] = None
    query: Optional[Query] = None
    qrel: Optional[Qrels] = None

    try:
        document = _map_document_record(next(_iter_raw_documents(dataset_name)))
    except StopIteration:
        pass

    try:
        query = _map_query_record(next(_iter_raw_queries(dataset_name)))
    except StopIteration:
        pass

    try:
        query_id, doc_id, relevance = _map_qrel_record(
            next(_iter_raw_qrels(dataset_name))
        )
        qrel = {query_id: {doc_id: relevance}}
    except StopIteration:
        pass

    return DatasetSamples(document=document, query=query, qrel=qrel)


def load_document_by_id(
    doc_id: str,
    dataset_name: Optional[str] = None,
) -> Optional[Document]:
    """Load a single document by id via ir_datasets streaming.

    Uses a process-local cache keyed by dataset + doc_id. Intended as the
    third-tier fallback behind in-memory and PostgreSQL resolution.
    """
    name = _resolve_dataset_name(dataset_name)
    normalized = str(doc_id)
    cache_key = f"{name}:{normalized}"
    if cache_key in _document_by_id_cache:
        return _document_by_id_cache[cache_key]

    try:
        for raw_doc in _iter_raw_documents(name):
            if str(raw_doc.doc_id) == normalized:
                document = _map_document_record(raw_doc)
                _document_by_id_cache[cache_key] = document
                return document
    except DatasetLoadError:
        return None
    return None


_document_by_id_cache: dict[str, Document] = {}


def clear_document_by_id_cache() -> None:
    """Clear the process-local single-document cache (for tests)."""
    _document_by_id_cache.clear()


def clear_dataset_cache() -> None:
    """Clear the in-memory dataset cache (useful for tests)."""
    _dataset_cache.clear()
    _document_by_id_cache.clear()


def download_dataset(dataset_name: Optional[str] = None) -> dict[str, int]:
    """Download and verify the full dataset via ir_datasets (streams all splits).

    Triggers ir_datasets to fetch and cache corpus files locally, then counts
    documents, queries, and qrel judgments. For beir/webis-touche2020/v2 this
    is ~227 MB and ~382k documents.
    """
    name = _resolve_dataset_name(dataset_name)
    _get_dataset(name)

    doc_count = sum(1 for _ in _iter_raw_documents(name))
    query_count = sum(1 for _ in _iter_raw_queries(name))
    qrel_count = sum(1 for _ in _iter_raw_qrels(name))

    return {
        "documents": doc_count,
        "queries": query_count,
        "qrels": qrel_count,
    }
