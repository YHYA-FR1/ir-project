"""UI/API wiring tests for RAG chat."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient

from ui.api import app
from ui.services import IRWebService
from utils.schemas import Document, SearchResult


@pytest.fixture
def client() -> TestClient:
    return TestClient(app)


def test_rag_config_endpoint(client: TestClient) -> None:
    response = client.get("/api/rag/config")
    assert response.status_code == 200
    data = response.json()
    assert "provider" in data
    assert "models" in data


def test_create_rag_session(client: TestClient) -> None:
    response = client.post("/api/rag/sessions", json={"retriever_model": "tfidf"})
    assert response.status_code == 200
    data = response.json()
    assert data["session_id"]
    assert data["retriever_model"] == "tfidf"


def test_rag_chat_page_served(client: TestClient) -> None:
    response = client.get("/rag")
    assert response.status_code == 200
    assert "RAG Chat" in response.text


@patch("runtime.rag_runtime.run_rag_chat")
def test_ir_web_service_rag_chat(mock_run_rag_chat: MagicMock) -> None:
    from rag.models import RAGResponse, RAGSource

    service = IRWebService()
    docs = [Document(doc_id="d1", text="python language", title="Python")]
    from runtime.interactive_search import build_indexed_session
    from runtime.runtime_mode import RuntimeConfig

    session = build_indexed_session(RuntimeConfig(mode="integrated", model="tfidf"), docs)
    service._session = session
    service._state = MagicMock(model="tfidf", use_stub=False, dataset="test")
    service._runtime_cfg = RuntimeConfig(mode="integrated")

    chat_payload = service.create_chat_session(retriever_model="tfidf")
    mock_run_rag_chat.return_value = RAGResponse(
        answer="Python is a programming language.",
        sources=[RAGSource(doc_id="d1", score=1.0, snippet="python language")],
        query="What is Python?",
        model="tfidf",
        retrieved_count=1,
        provider="mock",
    )

    result = service.rag_chat(
        session_id=chat_payload["session_id"],
        message="What is Python?",
        use_mock_llm=True,
        top_k=3,
    )
    assert result["answer"]
    assert result["sources"]
    mock_run_rag_chat.assert_called_once()


def test_rag_chat_requires_index(client: TestClient) -> None:
    session = client.post("/api/rag/sessions", json={"retriever_model": "tfidf"}).json()
    response = client.post(
        "/api/rag/chat",
        json={
            "session_id": session["session_id"],
            "message": "hello",
            "use_mock_llm": True,
        },
    )
    assert response.status_code == 409
