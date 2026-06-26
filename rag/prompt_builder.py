"""Prompt construction for grounded RAG answers."""

from __future__ import annotations

from rag.models import ChatMessage, RAGConfig


SYSTEM_INSTRUCTIONS = (
    "You are an academic information retrieval assistant. "
    "Answer the user's question using ONLY the provided context. "
    "If the context is insufficient, say you cannot answer from the documents. "
    "Cite document ids like [1], [2] when referencing evidence. "
    "Be concise and factual — at most 4 short sentences."
)


def build_rag_prompt(
    question: str,
    context_block: str,
    *,
    history: list[ChatMessage] | None = None,
    config: RAGConfig | None = None,
) -> str:
    """Build a single prompt string for the configured LLM provider."""
    _ = config
    sections: list[str] = [SYSTEM_INSTRUCTIONS, f"Context:\n{context_block}"]

    if history:
        history_lines: list[str] = []
        for message in history:
            if message.role == "user":
                history_lines.append(f"User: {message.content}")
            elif message.role == "assistant":
                history_lines.append(f"Assistant: {message.content}")
        if history_lines:
            sections.append("Conversation history:\n" + "\n".join(history_lines))

    sections.append(f"Question: {question.strip()}")
    sections.append("Answer:")
    return "\n\n".join(sections)
