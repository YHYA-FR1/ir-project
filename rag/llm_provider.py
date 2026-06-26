"""LLM provider abstraction for RAG answer generation."""

from __future__ import annotations

import json
import re
from typing import Any, Iterator, Protocol, runtime_checkable
from urllib import error, request


@runtime_checkable
class LLMProvider(Protocol):
    """Generate a grounded answer from a fully constructed prompt."""

    @property
    def provider_name(self) -> str:
        ...

    def is_available(self) -> bool:
        ...

    def generate_answer(self, prompt: str, *, stream: bool = False) -> str:
        ...

    def stream_answer(self, prompt: str) -> Iterator[str]:
        ...


class MockLLMProvider:
    """Deterministic provider for unit tests and offline demos."""

    provider_name = "mock"

    def __init__(self, *, template: str | None = None) -> None:
        self._template = template or (
            "Based on the retrieved documents, here is a concise answer: "
            "{summary}"
        )

    def is_available(self) -> bool:
        return True

    def generate_answer(self, prompt: str, *, stream: bool = False) -> str:
        summary = _extract_context_summary(prompt)
        answer = self._template.format(summary=summary)
        if stream:
            return answer
        return answer

    def stream_answer(self, prompt: str) -> Iterator[str]:
        answer = self.generate_answer(prompt)
        for token in answer.split():
            yield token + " "


class OllamaProvider:
    """Ollama-backed LLM provider (default model: llama3.2:1b)."""

    provider_name = "ollama"

    def __init__(
        self,
        *,
        model: str = "llama3.2:1b",
        base_url: str = "http://localhost:11434",
        timeout_seconds: float = 120.0,
        max_tokens: int = 256,
    ) -> None:
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.timeout_seconds = timeout_seconds
        self.max_tokens = max_tokens

    def _generation_options(self) -> dict[str, Any]:
        return {
            "num_predict": self.max_tokens,
            "temperature": 0.2,
        }

    def is_available(self) -> bool:
        try:
            req = request.Request(
                f"{self.base_url}/api/tags",
                method="GET",
                headers={"Content-Type": "application/json"},
            )
            with request.urlopen(req, timeout=5.0) as response:
                return response.status == 200
        except (error.URLError, error.HTTPError, TimeoutError, OSError):
            return False

    def generate_answer(self, prompt: str, *, stream: bool = False) -> str:
        if stream:
            return "".join(self.stream_answer(prompt)).strip()

        payload = json.dumps(
            {
                "model": self.model,
                "prompt": prompt,
                "stream": False,
                "options": self._generation_options(),
            }
        ).encode("utf-8")
        req = request.Request(
            f"{self.base_url}/api/generate",
            data=payload,
            method="POST",
            headers={"Content-Type": "application/json"},
        )
        try:
            with request.urlopen(req, timeout=self.timeout_seconds) as response:
                body = json.loads(response.read().decode("utf-8"))
        except error.URLError as exc:
            raise RuntimeError(f"Ollama request failed: {exc}") from exc

        answer = str(body.get("response", "")).strip()
        if not answer:
            raise RuntimeError("Ollama returned an empty response.")
        return answer

    def stream_answer(self, prompt: str) -> Iterator[str]:
        payload = json.dumps(
            {
                "model": self.model,
                "prompt": prompt,
                "stream": True,
                "options": self._generation_options(),
            }
        ).encode("utf-8")
        req = request.Request(
            f"{self.base_url}/api/generate",
            data=payload,
            method="POST",
            headers={"Content-Type": "application/json"},
        )
        try:
            with request.urlopen(req, timeout=self.timeout_seconds) as response:
                for raw_line in response:
                    line = raw_line.decode("utf-8").strip()
                    if not line:
                        continue
                    chunk = json.loads(line)
                    token = chunk.get("response", "")
                    if token:
                        yield token
                    if chunk.get("done"):
                        break
        except error.URLError as exc:
            raise RuntimeError(f"Ollama streaming request failed: {exc}") from exc


def create_llm_provider(
    provider: str,
    *,
    model: str = "llama3.2:1b",
    base_url: str = "http://localhost:11434",
    max_tokens: int = 256,
) -> LLMProvider:
    """Factory for configured LLM backends."""
    normalized = provider.lower().strip()
    if normalized == "mock":
        return MockLLMProvider()
    if normalized == "ollama":
        return OllamaProvider(model=model, base_url=base_url, max_tokens=max_tokens)
    raise ValueError(f"Unknown RAG LLM provider: {provider!r}")


def _extract_context_summary(prompt: str) -> str:
    match = re.search(r"Context:\s*(.+?)\s*Question:", prompt, flags=re.DOTALL)
    if not match:
        return "the provided context."
    context = match.group(1).strip()
    if len(context) > 240:
        return context[:237] + "..."
    return context or "the provided context."
