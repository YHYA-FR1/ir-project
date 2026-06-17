"""BM25 retriever using a pre-built or injected BM25 index."""

from __future__ import annotations

from typing import Any

import config
from indexing.bm25_index import BM25Index
from retrieval.base import BaseRetriever
from retrieval.text_utils import Tokenizer, tokenize
from utils.schemas import Document, SearchResult, Tokens


def _rank_scores(
    scores: dict[str, float],
    model_name: str,
    top_k: int,
) -> list[SearchResult]:
    """Convert a doc_id -> score mapping into ranked SearchResult objects."""
    if not scores or top_k <= 0:
        return []

    ranked_doc_ids = sorted(
        scores.keys(),
        key=lambda doc_id: (-scores[doc_id], doc_id),
    )[:top_k]

    return [
        SearchResult(
            doc_id=doc_id,
            score=float(scores[doc_id]),
            rank=index + 1,
            model=model_name,
        )
        for index, doc_id in enumerate(ranked_doc_ids)
    ]


class BM25Retriever(BaseRetriever):
    """Retrieve documents using BM25 over tokenized text."""

    model_name = config.MODEL_NAMES["bm25"]

    def __init__(
        self,
        documents: list[Document],
        preprocessor: Tokenizer | None = None,
        index: BM25Index | None = None,
        k1: float | None = None,
        b: float | None = None,
    ) -> None:
        self._documents = documents
        self._preprocessor = preprocessor
        self._index = index or BM25Index(k1=k1, b=b)
        self._tokenized_docs = self._tokenize_documents(documents)
        if index is None:
            self._index.build(documents, self._tokenized_docs)

    def _tokenize_documents(self, documents: list[Document]) -> list[Tokens]:
        return [tokenize(doc.text, self._preprocessor) for doc in documents]

    def search(
        self,
        query_text: str,
        top_k: int = 10,
        **kwargs: Any,
    ) -> list[SearchResult]:
        """Search using the BM25 ranking function."""
        query_tokens = tokenize(query_text, self._preprocessor)
        if not query_tokens:
            return []

        scores = self._index.get_scores(query_tokens)
        return _rank_scores(scores, self.model_name, top_k)
