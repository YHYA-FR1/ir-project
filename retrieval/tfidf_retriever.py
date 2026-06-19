"""TF-IDF retriever using cosine similarity over indexed vectors."""

from __future__ import annotations

from typing import Any

import config
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from indexing.tfidf_index import TfidfIndex
from preprocessing.preprocessing_manager import (
    LexicalTextProfile,
    StubPlaceholderProfile,
    lexical_profile_from_preprocessor,
)
from preprocessing.text_preprocessor import PlaceholderTextPreprocessor, Preprocessor
from retrieval.base import BaseRetriever
from utils.schemas import Document
from utils.schemas import SearchResult


class TfidfRetriever(BaseRetriever):
    """TF-IDF retriever using cosine similarity over indexed vectors.

    Text normalization is applied via an injected ``LexicalTextProfile``.
    The same profile processes documents at fit time and queries at search time.
    """

    model_name = config.MODEL_NAMES["tfidf"]

    def __init__(
        self,
        index: TfidfIndex | None = None,
        text_profile: LexicalTextProfile | None = None,
        preprocessor: Preprocessor | None = None,
    ) -> None:
        self.index = index or TfidfIndex()
        if text_profile is not None:
            self._profile = text_profile
        elif preprocessor is not None:
            self._profile = lexical_profile_from_preprocessor(preprocessor)
        else:
            self._profile = StubPlaceholderProfile(PlaceholderTextPreprocessor())

    @property
    def text_profile(self) -> LexicalTextProfile:
        return self._profile

    def fit(self, documents: list[Document], tokenized_docs: list[list[str]]) -> None:
        """Build index from prepared documents and tokenized text."""
        self.index.build(documents=documents, tokenized_docs=tokenized_docs)

    def search(
        self,
        query_text: str,
        top_k: int = 10,
        **kwargs: Any,
    ) -> list[SearchResult]:
        """Search using the TF-IDF vector space model."""
        if not self.index.is_built or self.index.document_vectors is None:
            raise ValueError("TF-IDF index is not built. Call fit() before search().")

        query_tokens = kwargs.get("query_tokens")
        if query_tokens is None:
            query_tokens = self._profile.process_query(query_text)

        query_vector = self.index.transform_query(query_tokens)
        similarities = cosine_similarity(query_vector, self.index.document_vectors).ravel()

        if len(similarities) == 0:
            return []

        top_k = max(0, min(top_k, len(similarities)))
        if top_k == 0:
            return []

        top_indices = np.argsort(-similarities)[:top_k]
        results: list[SearchResult] = []
        for rank, idx in enumerate(top_indices, start=1):
            results.append(
                SearchResult(
                    doc_id=self.index.doc_ids[idx],
                    score=float(similarities[idx]),
                    rank=rank,
                    model=self.model_name,
                )
            )
        return results
