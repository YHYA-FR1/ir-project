"""Data models for the RAG service layer."""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Literal

MessageRole = Literal["user", "assistant", "system"]


@dataclass
class RAGSource:
    """One cited document used to ground a generated answer."""

    doc_id: str
    score: float
    snippet: str
    title: str = ""
    rank: int = 0
    doc_number: int | None = None
    doc_label: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "doc_id": self.doc_id,
            "doc_number": self.doc_number,
            "doc_label": self.doc_label or self.doc_id,
            "score": self.score,
            "snippet": self.snippet,
            "title": self.title,
            "rank": self.rank,
        }


@dataclass
class RAGResponse:
    """Structured RAG output: generated answer plus source citations."""

    answer: str
    sources: list[RAGSource]
    query: str
    model: str
    retrieved_count: int = 0
    provider: str = ""
    retrieved_results: list[Any] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "answer": self.answer,
            "sources": [source.to_dict() for source in self.sources],
            "query": self.query,
            "model": self.model,
            "retrieved_count": self.retrieved_count,
            "provider": self.provider,
            "metadata": self.metadata,
        }


@dataclass
class RAGConfig:
    """Runtime RAG settings (mirrors ``config.RAG`` / ``RuntimeConfig``)."""

    enabled: bool = False
    provider: str = "ollama"
    model: str = "llama3.2:1b"
    top_k: int = 10
    max_context_chunks: int = 5
    max_context_length: int = 4000
    chunk_size: int = 800
    chunk_overlap: int = 64
    max_tokens: int = 256
    retrieval_mode: str = "chunk"  # "chunk" | "document"
    ollama_base_url: str = "http://localhost:11434"
    include_conversation_history: bool = True
    max_history_messages: int = 6

    @classmethod
    def from_project_config(cls, overrides: dict[str, Any] | None = None) -> RAGConfig:
        import config as project_config

        rag = getattr(project_config, "RAG", {})
        base = cls(
            enabled=rag.get("enabled", False),
            provider=rag.get("provider", "ollama"),
            model=rag.get("model", "llama3.2:1b"),
            top_k=rag.get("top_k", project_config.DEFAULT_TOP_K),
            max_context_chunks=rag.get("max_context_chunks", 5),
            max_context_length=rag.get("max_context_length", 4000),
            chunk_size=rag.get("chunk_size", 800),
            chunk_overlap=rag.get("chunk_overlap", 64),
            max_tokens=rag.get("max_tokens", 256),
            retrieval_mode=rag.get("retrieval_mode", "chunk"),
            ollama_base_url=rag.get("ollama_base_url", "http://localhost:11434"),
            include_conversation_history=rag.get("include_conversation_history", True),
            max_history_messages=rag.get("max_history_messages", 6),
        )
        if overrides:
            for key, value in overrides.items():
                if hasattr(base, key):
                    setattr(base, key, value)
        return base


@dataclass
class ChatMessage:
    """One turn in a RAG chat session."""

    role: MessageRole
    content: str
    timestamp: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    sources: list[RAGSource] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "role": self.role,
            "content": self.content,
            "timestamp": self.timestamp,
            "sources": [source.to_dict() for source in self.sources],
            "metadata": self.metadata,
        }


@dataclass
class ChatSession:
    """Lightweight in-memory conversational context for RAG chat."""

    session_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    messages: list[ChatMessage] = field(default_factory=list)
    created_at: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    retriever_model: str = "tfidf"

    def add_user_message(self, content: str) -> ChatMessage:
        message = ChatMessage(role="user", content=content)
        self.messages.append(message)
        return message

    def add_assistant_message(
        self,
        content: str,
        *,
        sources: list[RAGSource] | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> ChatMessage:
        message = ChatMessage(
            role="assistant",
            content=content,
            sources=list(sources or []),
            metadata=dict(metadata or {}),
        )
        self.messages.append(message)
        return message

    def clear(self) -> None:
        self.messages.clear()

    def recent_messages(self, limit: int) -> list[ChatMessage]:
        if limit <= 0:
            return []
        return self.messages[-limit:]

    def to_dict(self) -> dict[str, Any]:
        return {
            "session_id": self.session_id,
            "created_at": self.created_at,
            "retriever_model": self.retriever_model,
            "messages": [message.to_dict() for message in self.messages],
        }
