"""BM25 retriever using a pre-built or injected BM25 index."""

from __future__ import annotations

from typing import Any

import config
from indexing.bm25_index import BM25Index
from preprocessing.preprocessing_manager import (
    LexicalTextProfile,
    lexical_profile_from_preprocessor,
)
from preprocessing.text_preprocessor import PlaceholderTextPreprocessor
from retrieval.base import BaseRetriever
from retrieval.text_utils import Tokenizer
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
    """Retrieve documents using BM25 over tokenized text.

    Text normalization is applied via an injected ``LexicalTextProfile``.
    The same profile processes documents at index time and queries at search time.
    """

    model_name = config.MODEL_NAMES["bm25"]

    def __init__(
        self,
        documents: list[Document],
        text_profile: LexicalTextProfile | None = None,
        preprocessor: Tokenizer | None = None,
        index: BM25Index | None = None,
        k1: float | None = None,
        b: float | None = None,
    ) -> None:
        self._documents = documents
        if text_profile is not None:
            self._profile = text_profile
        elif preprocessor is not None:
            self._profile = lexical_profile_from_preprocessor(preprocessor)  # type: ignore[arg-type]
        else:
            from preprocessing.preprocessing_manager import StubPlaceholderProfile

            self._profile = StubPlaceholderProfile(PlaceholderTextPreprocessor())
        self._index = index or BM25Index(k1=k1, b=b)
        if index is None:
            self._tokenized_docs = self._tokenize_documents(documents)
            self._index.build(documents, self._tokenized_docs)
        else:
            # Warm cache path: index already built and deserialized; query-time
            # tokenization only — do not re-tokenize the full corpus.
            self._tokenized_docs = []

    @property
    def text_profile(self) -> LexicalTextProfile:
        return self._profile

    def _tokenize_documents(self, documents: list[Document]) -> list[Tokens]:
        return [self._profile.process_document(doc.text) for doc in documents]

    def search(
        self,
        query_text: str,
        top_k: int = 10,
        **kwargs: Any,
    ) -> list[SearchResult]:
        """Search using the BM25 ranking function."""
        query_tokens = self._profile.process_query(query_text)
        if not query_tokens:
            return []

        scores = self._index.get_scores(query_tokens)
        return _rank_scores(scores, self.model_name, top_k)
