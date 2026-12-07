"""Modular Ollama embedding provider for semantic retrieval."""

from collections.abc import Sequence
import math
from typing import Protocol

import httpx

from app.core.config import settings


class EmbeddingProviderError(Exception):
    """Raised when embedding generation fails or returns an invalid response."""


class EmbeddingProvider(Protocol):
    """Protocol for text embedding providers."""

    def embed(self, text: str) -> list[float]:
        """Generate an embedding vector for a single text input."""
        ...

    def embed_batch(self, texts: Sequence[str]) -> list[list[float]]:
        """Generate embedding vectors for a sequence of text inputs."""
        ...


class OllamaEmbeddingProvider:
    """Generate text embeddings via a local Ollama server."""

    def __init__(
        self,
        base_url: str | None = None,
        model: str | None = None,
        expected_dimensions: int | None = None,
        timeout_seconds: float | None = None,
        batch_size: int | None = None,
        client: httpx.Client | None = None,
    ) -> None:
        raw_url = base_url if base_url is not None else settings.ollama_base_url
        self.base_url = raw_url.rstrip("/")
        self.model = model if model is not None else settings.ollama_embedding_model
        self.expected_dimensions = (
            expected_dimensions
            if expected_dimensions is not None
            else settings.embedding_dimensions
        )
        self.timeout_seconds = (
            timeout_seconds
            if timeout_seconds is not None
            else settings.ollama_timeout_seconds
        )
        self.batch_size = (
            batch_size if batch_size is not None else settings.embedding_batch_size
        )
        self._client = client

        if not self.base_url:
            raise ValueError("Ollama base URL cannot be empty.")
        if not self.model:
            raise ValueError("Ollama embedding model cannot be empty.")
        if self.expected_dimensions <= 0:
            raise ValueError("Expected embedding dimensions must be positive.")
        if self.timeout_seconds <= 0:
            raise ValueError("Ollama timeout must be positive.")
        if self.batch_size <= 0:
            raise ValueError("Embedding batch size must be positive.")

    @property
    def embed_url(self) -> str:
        """Full URL for the Ollama /api/embed endpoint."""
        return f"{self.base_url}/api/embed"

    def embed(self, text: str) -> list[float]:
        """Generate an embedding vector for a single non-empty text string."""
        if not text or not text.strip():
            raise EmbeddingProviderError("Input text for embedding cannot be empty.")

        vectors = self._request_embeddings([text])
        return vectors[0]

    def embed_batch(self, texts: Sequence[str]) -> list[list[float]]:
        """Generate embedding vectors for a sequence of non-empty text strings."""
        if not texts:
            return []

        for index, text in enumerate(texts):
            if not text or not text.strip():
                raise EmbeddingProviderError(
                    f"Input text at index {index} for embedding cannot be empty."
                )

        all_vectors: list[list[float]] = []
        for start in range(0, len(texts), self.batch_size):
            batch = list(texts[start : start + self.batch_size])
            all_vectors.extend(self._request_embeddings(batch))

        return all_vectors

    def _request_embeddings(self, inputs: list[str]) -> list[list[float]]:
        """Call Ollama /api/embed and validate the returned vectors."""
        payload = {
            "model": self.model,
            "input": inputs if len(inputs) > 1 else inputs[0],
        }

        try:
            if self._client is not None:
                response = self._client.post(
                    self.embed_url,
                    json=payload,
                    timeout=self.timeout_seconds,
                )
            else:
                with httpx.Client(timeout=self.timeout_seconds) as client:
                    response = client.post(self.embed_url, json=payload)
        except httpx.TimeoutException as exc:
            raise EmbeddingProviderError(
                f"Ollama embedding request timed out after {self.timeout_seconds}s."
            ) from exc
        except httpx.RequestError as exc:
            raise EmbeddingProviderError(
                f"Failed to connect to Ollama at {self.embed_url}: {exc}"
            ) from exc

        if response.status_code != 200:
            detail = response.text.strip()
            message = f"Ollama returned HTTP {response.status_code}"
            if detail:
                message = f"{message}: {detail}"
            raise EmbeddingProviderError(message)

        try:
            data = response.json()
        except ValueError as exc:
            raise EmbeddingProviderError(
                "Ollama returned an invalid JSON response."
            ) from exc

        return self._parse_and_validate_embeddings(data, expected_count=len(inputs))

    def _parse_and_validate_embeddings(
        self,
        data: object,
        expected_count: int,
    ) -> list[list[float]]:
        """Validate response structure, vector count, numeric types, and dimensions."""
        if not isinstance(data, dict):
            raise EmbeddingProviderError(
                "Ollama response payload must be a JSON object."
            )

        raw_embeddings = data.get("embeddings")
        if not isinstance(raw_embeddings, list):
            raise EmbeddingProviderError(
                "Ollama response is missing a valid 'embeddings' list."
            )

        if len(raw_embeddings) != expected_count:
            raise EmbeddingProviderError(
                f"Expected {expected_count} embedding(s), got {len(raw_embeddings)}."
            )

        validated: list[list[float]] = []
        for idx, raw_vector in enumerate(raw_embeddings):
            if not isinstance(raw_vector, list):
                raise EmbeddingProviderError(
                    f"Embedding at index {idx} is not a list."
                )
            if len(raw_vector) != self.expected_dimensions:
                raise EmbeddingProviderError(
                    f"Expected {self.expected_dimensions}-dimensional embedding, "
                    f"got {len(raw_vector)} at index {idx}."
                )

            vector: list[float] = []
            for value in raw_vector:
                if (
                    isinstance(value, bool)
                    or not isinstance(value, (int, float))
                    or not math.isfinite(value)
                ):
                    raise EmbeddingProviderError(
                        f"Embedding at index {idx} contains non-numeric or non-finite values."
                    )
                vector.append(float(value))
            validated.append(vector)

        return validated
