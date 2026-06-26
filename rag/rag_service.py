"""RAG service — retrieval via SearchEngine or chunk vector store, generation via LLM."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, Iterator

from rag.chunk_retriever import ChunkRetriever
from rag.context_builder import (
    build_context_block,
    build_context_from_chunk_hits,
    build_sources,
)
from rag.llm_provider import LLMProvider, create_llm_provider
from rag.models import ChatMessage, RAGConfig, RAGResponse, RAGSource
from rag.prompt_builder import build_rag_prompt
from search_engine.search_service import SearchEngine
from utils.schemas import Document, Query, SearchResult

SearchFn = Callable[[str, int], list[SearchResult]]


class RAGService:
    """Optional enhancement layer on top of the existing retrieval stack.

    Supports two retrieval modes:

    - ``document`` — classic path through ``SearchEngine`` (TF-IDF/BM25/…)
    - ``chunk`` — semantic search over a pre-built chunk vector store
    """

    def __init__(
        self,
        *,
        engine: SearchEngine | None = None,
        model: str,
        documents: dict[str, Document],
        llm_provider: LLMProvider | None = None,
        config: RAGConfig | None = None,
        search_fn: SearchFn | None = None,
        chunk_retriever: ChunkRetriever | None = None,
    ) -> None:
        retrieval_mode = (config or RAGConfig()).retrieval_mode
        if retrieval_mode == "chunk":
            if chunk_retriever is None:
                raise ValueError(
                    "RAG retrieval_mode='chunk' requires a ChunkRetriever."
                )
        elif engine is None and search_fn is None:
            raise ValueError("RAGService requires either engine or search_fn.")

        self._engine = engine
        self._model = model
        self._documents = documents
        self._config = config or RAGConfig()
        self._llm = llm_provider or create_llm_provider(
            self._config.provider,
            model=self._config.model,
            base_url=self._config.ollama_base_url,
            max_tokens=self._config.max_tokens,
        )
        self._search_fn = search_fn
        self._chunk_retriever = chunk_retriever

    @property
    def config(self) -> RAGConfig:
        return self._config

    @property
    def model(self) -> str:
        return self._model

    @property
    def llm_provider(self) -> LLMProvider:
        return self._llm

    @property
    def chunk_retriever(self) -> ChunkRetriever | None:
        return self._chunk_retriever

    def is_available(self) -> bool:
        """True when retrieval dependencies and the LLM backend are ready."""
        if self._config.retrieval_mode == "chunk":
            has_retrieval = (
                self._chunk_retriever is not None
                and self._chunk_retriever.store.is_ready()
            )
        else:
            has_retrieval = self._engine is not None or self._search_fn is not None
        return has_retrieval and self._llm.is_available()

    def retrieve(self, query_text: str, top_k: int | None = None) -> list[SearchResult]:
        """Retrieve top documents or chunk hits mapped to SearchResult rows."""
        k = top_k or self._config.top_k
        if self._config.retrieval_mode == "chunk":
            assert self._chunk_retriever is not None
            hits = self._chunk_retriever.search(query_text, k)
            return [
                SearchResult(
                    doc_id=hit.doc_id,
                    score=float(hit.score),
                    rank=int(hit.rank),
                    model="rag_chunk",
                )
                for hit in hits
            ]
        return self._search(query_text, k)

    def generate(
        self,
        query_text: str,
        context_documents: list[Document],
        *,
        ranked_results: list[SearchResult] | None = None,
        history: list[ChatMessage] | None = None,
        stream: bool = False,
    ) -> str:
        """Generate an answer grounded in the supplied documents."""
        if ranked_results is None:
            ranked_results = [
                SearchResult(
                    doc_id=doc.doc_id,
                    score=0.0,
                    rank=index + 1,
                    model=self._model,
                )
                for index, doc in enumerate(context_documents)
            ]

        context_block, _ = self._build_context(ranked_results, query_text)
        history_slice = self._history_slice(history)
        prompt = build_rag_prompt(
            query_text,
            context_block,
            history=history_slice,
            config=self._config,
        )
        return self._llm.generate_answer(prompt, stream=stream)

    def stream_generate(
        self,
        query_text: str,
        *,
        ranked_results: list[SearchResult],
        history: list[ChatMessage] | None = None,
    ) -> Iterator[str]:
        """Stream tokens from the LLM for chat UIs."""
        context_block, _ = self._build_context(ranked_results, query_text)
        history_slice = self._history_slice(history)
        prompt = build_rag_prompt(
            query_text,
            context_block,
            history=history_slice,
            config=self._config,
        )
        yield from self._llm.stream_answer(prompt)

    def answer(
        self,
        query_text: str,
        *,
        top_k: int | None = None,
        history: list[ChatMessage] | None = None,
        stream: bool = False,
    ) -> RAGResponse:
        """End-to-end RAG: retrieve → build context → generate → cite sources."""
        question = query_text.strip()
        if not question:
            return RAGResponse(
                answer="Please provide a non-empty question.",
                sources=[],
                query=query_text,
                model=self._model,
                retrieved_count=0,
                provider=self._llm.provider_name,
                metadata={"status": "empty_query"},
            )

        results = self.retrieve(question, top_k=top_k)
        context_block, cited_sources = self._build_context(results, question)
        history_slice = self._history_slice(history)
        prompt = build_rag_prompt(
            question,
            context_block,
            history=history_slice,
            config=self._config,
        )
        answer_text = self._llm.generate_answer(prompt, stream=stream)

        if not cited_sources:
            cited_sources = build_sources(results, self._documents)

        return RAGResponse(
            answer=answer_text,
            sources=cited_sources,
            query=question,
            model=self._model,
            retrieved_count=len(results),
            provider=self._llm.provider_name,
            retrieved_results=results,
            metadata={
                "context_length": len(context_block),
                "top_k": top_k or self._config.top_k,
                "retrieval_mode": self._config.retrieval_mode,
                "context_chunk_count": context_block.count("\n\n") + 1
                if context_block
                else 0,
                "context_uses_document_text": bool(context_block)
                and "score=" in context_block,
            },
        )

    def _build_context(
        self,
        results: list[SearchResult],
        query_text: str,
    ) -> tuple[str, list[RAGSource]]:
        if self._config.retrieval_mode == "chunk":
            assert self._chunk_retriever is not None
            hits = self._chunk_retriever.search(
                query_text,
                top_k=self._config.top_k,
            )
            return build_context_from_chunk_hits(
                hits,
                self._documents,
                config=self._config,
            )
        return build_context_block(
            results,
            self._documents,
            config=self._config,
        )

    def _search(self, query_text: str, top_k: int) -> list[SearchResult]:
        if self._search_fn is not None:
            return self._search_fn(query_text, top_k)
        assert self._engine is not None
        return self._engine.search(query_text, model=self._model, top_k=top_k)

    def _history_slice(self, history: list[ChatMessage] | None) -> list[ChatMessage]:
        if not history or not self._config.include_conversation_history:
            return []
        return history[-self._config.max_history_messages :]


def create_rag_service(
    *,
    engine: SearchEngine | None = None,
    model: str,
    documents: dict[str, Document],
    config: RAGConfig | None = None,
    llm_provider: LLMProvider | None = None,
    search_fn: SearchFn | None = None,
    chunk_retriever: ChunkRetriever | None = None,
) -> RAGService:
    """Factory used by runtime and UI layers."""
    return RAGService(
        engine=engine,
        model=model,
        documents=documents,
        config=config,
        llm_provider=llm_provider,
        search_fn=search_fn,
        chunk_retriever=chunk_retriever,
    )
