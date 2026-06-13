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


def load_documents(
    dataset_name: Optional[str] = None,
    limit: Optional[int] = None,
) -> list[Document]:
    """Load documents from the dataset and return as Document contracts."""
    raise NotImplementedError("Document loading is not implemented yet.")


def load_queries(
    dataset_name: Optional[str] = None,
    limit: Optional[int] = None,
) -> list[Query]:
    """Load queries from the dataset and return as Query contracts."""
    raise NotImplementedError("Query loading is not implemented yet.")


def load_qrels(dataset_name: Optional[str] = None) -> Qrels:
    """Load relevance judgments from the dataset."""
    raise NotImplementedError("Qrels loading is not implemented yet.")


def iter_documents(dataset_name: Optional[str] = None) -> Iterator[Document]:
    """Lazy iterator over dataset documents. Implementation pending."""
    raise NotImplementedError("Document iteration is not implemented yet.")


def iter_queries(dataset_name: Optional[str] = None) -> Iterator[Query]:
    """Lazy iterator over dataset queries. Implementation pending."""
    raise NotImplementedError("Query iteration is not implemented yet.")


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
        raw_doc = next(dataset.docs_iter())
        document = Document(
            doc_id=raw_doc.doc_id,
            text=raw_doc.text[:200],
            title=getattr(raw_doc, "title", None),
        )
    except StopIteration:
        pass

    try:
        raw_query = next(dataset.queries_iter())
        query = Query(query_id=raw_query.query_id, text=raw_query.text)
    except StopIteration:
        pass

    try:
        raw_qrel = next(dataset.qrels_iter())
        qrel = {raw_qrel.query_id: {raw_qrel.doc_id: raw_qrel.relevance}}
    except StopIteration:
        pass

    return DatasetSamples(document=document, query=query, qrel=qrel)
