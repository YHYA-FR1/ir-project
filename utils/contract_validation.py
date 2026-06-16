"""Lightweight contract validation for day-1 integration checks."""

from __future__ import annotations

from retrieval.base import BaseRetriever, Retriever
from retrieval.stub_retriever import StubRetriever
from search_engine.search_service import (
    EmptyRegistryError,
    InvalidRetrieverError,
    RetrieverNotFoundError,
    SearchEngine,
)
from utils.schemas import Document, SearchResult


def example_document() -> Document:
    """Minimal Document instantiation proving the frozen contract."""
    return Document(doc_id="doc_example", text="sample document text", title=None)


def example_search_result() -> SearchResult:
    """Minimal SearchResult instantiation proving the frozen contract."""
    return SearchResult(doc_id="doc_example", score=1.0, rank=1, model="tfidf")


def validate_retriever_contract(retriever: BaseRetriever) -> None:
    """Verify a retriever follows the frozen search signature."""
    if not isinstance(retriever, Retriever):
        raise TypeError(f"{type(retriever).__name__} does not satisfy Retriever protocol")

    results = retriever.search("contract validation query", top_k=3)
    if not isinstance(results, list):
        raise TypeError("search() must return list[SearchResult]")

    for item in results:
        if not isinstance(item, SearchResult):
            raise TypeError("Each search result must be a SearchResult instance")
        if not isinstance(item.doc_id, str):
            raise TypeError("SearchResult.doc_id must be str")
        if not isinstance(item.score, float):
            raise TypeError("SearchResult.score must be float")
        if not isinstance(item.rank, int):
            raise TypeError("SearchResult.rank must be int")
        if not isinstance(item.model, str):
            raise TypeError("SearchResult.model must be str")


def validate_search_engine_wiring() -> None:
    """Verify SearchEngine delegates to a retriever with the agreed signature."""
    retriever = StubRetriever(model_name="tfidf")
    engine = SearchEngine(retrievers={"tfidf": retriever})
    results = engine.search("engine wiring check", model="tfidf", top_k=2)

    if not results:
        raise ValueError("SearchEngine must return results from a compliant retriever")
    validate_retriever_contract(retriever)


def validate_search_engine_registry() -> None:
    """Verify dynamic registration and router error handling."""
    engine = SearchEngine()
    try:
        engine.search("registry check")
    except EmptyRegistryError:
        pass
    else:
        raise ValueError("SearchEngine must raise EmptyRegistryError on empty registry")

    engine.register("tfidf", StubRetriever(model_name="tfidf"))
    try:
        engine.search("registry check", model="bm25")
    except RetrieverNotFoundError:
        pass
    else:
        raise ValueError("SearchEngine must raise RetrieverNotFoundError for unknown model")

    try:
        engine.register("", StubRetriever(model_name="tfidf"))
    except InvalidRetrieverError:
        pass
    else:
        raise ValueError("SearchEngine must raise InvalidRetrieverError for empty name")


def validate_all_contracts() -> None:
    """Run all day-1 contract checks."""
    doc = example_document()
    result = example_search_result()

    if doc.title is not None and not isinstance(doc.title, str):
        raise TypeError("Document.title must be str or None")

    if result.rank != 1:
        raise ValueError("Example SearchResult contract check failed")

    validate_retriever_contract(StubRetriever(model_name="tfidf"))
    validate_search_engine_wiring()
    validate_search_engine_registry()
