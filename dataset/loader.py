"""Single entry point for dataset access across the project."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterator, Optional

import config
from utils.schemas import Document, Qrels, Query


@dataclass
class DatasetSamples:
    """First available samples from the dataset for sanity checks."""

    document: Optional[Document] = None
    query: Optional[Query] = None
    qrel: Optional[Qrels] = None


def load_dataset(dataset_name: Optional[str] = None) -> Any:
    """Load and return the ir_datasets dataset handle.

    Does not iterate or load data; returns the dataset object only.
    """
    import ir_datasets

    name = dataset_name or config.DATASET_NAME
    return ir_datasets.load(name)


def _to_document(raw_doc: Any) -> Document:
    return Document(
        doc_id=raw_doc.doc_id,
        text=raw_doc.text,
        title=getattr(raw_doc, "title", None),
    )


def _to_query(raw_query: Any) -> Query:
    return Query(query_id=raw_query.query_id, text=raw_query.text)


def download_dataset(
    dataset_name: Optional[str] = None,
    *,
    include_docs: bool = True,
    include_queries: bool = True,
    include_qrels: bool = True,
) -> dict[str, int]:
    """Force download and cache the dataset by consuming all iterators.

    ``ir_datasets.load`` only returns a handle; data is fetched lazily on first
    iteration. Walking every iterator downloads and caches files locally.
    """
    dataset = load_dataset(dataset_name)
    counts: dict[str, int] = {}

    if include_docs:
        counts["documents"] = sum(1 for _ in dataset.docs_iter())
    if include_queries:
        counts["queries"] = sum(1 for _ in dataset.queries_iter())
    if include_qrels:
        counts["qrels"] = sum(1 for _ in dataset.qrels_iter())

    return counts


def load_documents(
    dataset_name: Optional[str] = None,
    limit: Optional[int] = None,
) -> list[Document]:
    """Load documents from the dataset and return as Document contracts."""
    dataset = load_dataset(dataset_name)
    documents: list[Document] = []
    for raw_doc in dataset.docs_iter():
        documents.append(_to_document(raw_doc))
        if limit is not None and len(documents) >= limit:
            break
    return documents


def load_queries(
    dataset_name: Optional[str] = None,
    limit: Optional[int] = None,
) -> list[Query]:
    """Load queries from the dataset and return as Query contracts."""
    dataset = load_dataset(dataset_name)
    queries: list[Query] = []
    for raw_query in dataset.queries_iter():
        queries.append(_to_query(raw_query))
        if limit is not None and len(queries) >= limit:
            break
    return queries


def load_qrels(dataset_name: Optional[str] = None) -> Qrels:
    """Load relevance judgments from the dataset."""
    dataset = load_dataset(dataset_name)
    qrels: Qrels = {}
    for raw_qrel in dataset.qrels_iter():
        qrels.setdefault(raw_qrel.query_id, {})[raw_qrel.doc_id] = raw_qrel.relevance
    return qrels


def iter_documents(dataset_name: Optional[str] = None) -> Iterator[Document]:
    """Lazy iterator over dataset documents."""
    dataset = load_dataset(dataset_name)
    for raw_doc in dataset.docs_iter():
        yield _to_document(raw_doc)


def iter_queries(dataset_name: Optional[str] = None) -> Iterator[Query]:
    """Lazy iterator over dataset queries."""
    dataset = load_dataset(dataset_name)
    for raw_query in dataset.queries_iter():
        yield _to_query(raw_query)


def peek_first_samples(dataset_name: Optional[str] = None) -> DatasetSamples:
    """Fetch the first document, query, and qrel without full dataset loading."""
    try:
        dataset = load_dataset(dataset_name)
    except Exception:
        return DatasetSamples()

    document: Optional[Document] = None
    query: Optional[Query] = None
    qrel: Optional[Qrels] = None

    try:
        parsed = _to_document(next(dataset.docs_iter()))
        document = Document(
            doc_id=parsed.doc_id,
            text=parsed.text[:200],
            title=parsed.title,
        )
    except StopIteration:
        pass

    try:
        raw_query = next(dataset.queries_iter())
        query = _to_query(raw_query)
    except StopIteration:
        pass

    try:
        raw_qrel = next(dataset.qrels_iter())
        qrel = {raw_qrel.query_id: {raw_qrel.doc_id: raw_qrel.relevance}}
    except StopIteration:
        pass

    return DatasetSamples(document=document, query=query, qrel=qrel)
