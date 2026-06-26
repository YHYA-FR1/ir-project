"""Tests for RAG chunk indexing, vector store, and chunk retrieval."""

from __future__ import annotations

import numpy as np
import pytest

from rag.chunk_embedder import create_chunk_encoder
from rag.chunk_retriever import ChunkRetriever
from rag.chunking import build_corpus_chunks, chunk_document_for_index
from rag.context_builder import build_context_from_chunk_hits
from rag.llm_provider import MockLLMProvider
from rag.models import RAGConfig
from rag.rag_service import RAGService
from rag.vector_store import ChunkHit, ChunkVectorStore
from utils.schemas import Document


@pytest.fixture
def sample_documents() -> list[Document]:
    long_body = (
        "Machine learning enables computers to learn from data. "
        "Deep learning uses neural networks with many layers. "
        "Information retrieval ranks documents for user queries."
    )
    return [
        Document(doc_id="d1", title="ML Intro", text=long_body),
        Document(doc_id="d2", title="Java", text="Java is used for enterprise software."),
    ]


def test_chunk_document_for_index_creates_records(sample_documents) -> None:
    records = chunk_document_for_index(
        sample_documents[0],
        chunk_size=80,
        chunk_overlap=20,
    )
    assert len(records) >= 2
    assert records[0].doc_id == "d1"
    assert records[0].chunk_index == 0


def test_chunk_vector_store_search_returns_hits(sample_documents) -> None:
    records = build_corpus_chunks(
        sample_documents,
        chunk_size=120,
        chunk_overlap=0,
    )
    encoder = create_chunk_encoder(use_hash_encoder=True)
    vectors = encoder.encode([record.text for record in records])
    store = ChunkVectorStore(backend="numpy")
    store.add_chunks(records, vectors)

    query_vector = encoder.encode(["machine learning neural networks"])[0]
    hits = store.search(query_vector, top_k=3)
    assert hits
    assert all(isinstance(hit, ChunkHit) for hit in hits)
    assert hits[0].rank == 1


def test_chunk_retriever_search(sample_documents) -> None:
    records = build_corpus_chunks(sample_documents, chunk_size=120, chunk_overlap=0)
    encoder = create_chunk_encoder(use_hash_encoder=True)
    vectors = encoder.encode([record.text for record in records])
    store = ChunkVectorStore()
    store.add_chunks(records, vectors)
    retriever = ChunkRetriever(store, encoder=encoder)
    hits = retriever.search("machine learning", top_k=2)
    assert len(hits) <= 2
    assert hits[0].text


def test_build_context_from_chunk_hits(sample_documents) -> None:
    doc_map = {doc.doc_id: doc for doc in sample_documents}
    hits = [
        ChunkHit(
            chunk_id="d1::chunk_0",
            doc_id="d1",
            chunk_index=0,
            text="Machine learning enables computers to learn from data.",
            title="ML Intro",
            score=0.91,
            rank=1,
        )
    ]
    block, sources = build_context_from_chunk_hits(
        hits,
        doc_map,
        config=RAGConfig(max_context_chunks=2, max_context_length=2000),
    )
    assert "Machine learning" in block
    assert sources[0].doc_id == "d1"


def test_rag_service_chunk_mode_answer(sample_documents) -> None:
    records = build_corpus_chunks(sample_documents, chunk_size=200, chunk_overlap=0)
    encoder = create_chunk_encoder(use_hash_encoder=True)
    vectors = encoder.encode([record.text for record in records])
    store = ChunkVectorStore()
    store.add_chunks(records, vectors)
    retriever = ChunkRetriever(store, encoder=encoder)
    doc_map = {doc.doc_id: doc for doc in sample_documents}

    service = RAGService(
        model="rag_chunk",
        documents=doc_map,
        llm_provider=MockLLMProvider(),
        config=RAGConfig(retrieval_mode="chunk", top_k=2, max_context_chunks=2),
        chunk_retriever=retriever,
    )
    response = service.answer("What is machine learning?")
    assert response.answer
    assert response.metadata.get("retrieval_mode") == "chunk"
    assert response.sources


def test_vector_store_roundtrip(tmp_path, sample_documents) -> None:
    records = build_corpus_chunks(sample_documents, chunk_size=100, chunk_overlap=0)
    vectors = np.ones((len(records), 4), dtype=np.float32)
    store = ChunkVectorStore()
    store.add_chunks(records, vectors)
    store.save(tmp_path)
    loaded = ChunkVectorStore.load(tmp_path)
    assert loaded.chunk_count == len(records)
