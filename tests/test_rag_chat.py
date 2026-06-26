"""Tests for RAG chat session memory."""

from __future__ import annotations

from rag.models import ChatSession, RAGSource


def test_chat_session_adds_messages() -> None:
    session = ChatSession(retriever_model="bm25")
    session.add_user_message("What is TF-IDF?")
    session.add_assistant_message(
        "TF-IDF weights terms by frequency.",
        sources=[RAGSource(doc_id="d1", score=1.0, snippet="TF-IDF vector space")],
    )
    assert len(session.messages) == 2
    assert session.messages[0].role == "user"
    assert session.messages[1].role == "assistant"
    assert session.messages[1].sources[0].doc_id == "d1"


def test_chat_session_clear() -> None:
    session = ChatSession()
    session.add_user_message("hello")
    session.clear()
    assert session.messages == []


def test_chat_session_recent_messages_limit() -> None:
    session = ChatSession()
    for index in range(10):
        session.add_user_message(f"message {index}")
    recent = session.recent_messages(3)
    assert len(recent) == 3
    assert recent[-1].content == "message 9"


def test_chat_session_to_dict() -> None:
    session = ChatSession(retriever_model="hybrid")
    session.add_user_message("hybrid retrieval")
    payload = session.to_dict()
    assert payload["retriever_model"] == "hybrid"
    assert payload["session_id"]
    assert len(payload["messages"]) == 1
