"""Unit tests for the Ollama embedding provider using mocked HTTP responses."""

import json

import httpx
import pytest

from app.services.embedding_provider import (
    EmbeddingProviderError,
    OllamaEmbeddingProvider,
)


def _make_provider(handler, **kwargs) -> OllamaEmbeddingProvider:
    transport = httpx.MockTransport(handler)
    client = httpx.Client(transport=transport)
    return OllamaEmbeddingProvider(
        base_url="http://localhost:11434",
        model="nomic-embed-text",
        expected_dimensions=768,
        client=client,
        **kwargs,
    )


def test_embed_single_text_parses_768_dim_vector():
    """embed() posts to /api/embed and returns a validated 768-dim float vector."""
    captured = {}
    expected_vec = [0.25] * 768

    def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        captured["body"] = json.loads(request.content.decode())
        return httpx.Response(
            200,
            json={"model": "nomic-embed-text", "embeddings": [expected_vec]},
        )

    provider = _make_provider(handler)
    vector = provider.embed("Water boils at 100 degrees Celsius.")

    assert captured["url"] == "http://localhost:11434/api/embed"
    assert captured["body"] == {
        "model": "nomic-embed-text",
        "input": "Water boils at 100 degrees Celsius.",
    }
    assert len(vector) == 768
    assert vector == expected_vec


def test_embed_batch_parses_multiple_vectors_and_handles_empty_list():
    """embed_batch() sends list input and returns aligned vectors."""
    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode())
        assert body["input"] == ["first", "second"]
        return httpx.Response(
            200,
            json={"embeddings": [[0.1] * 768, [0.2] * 768]},
        )

    provider = _make_provider(handler)

    assert provider.embed_batch([]) == []
    vectors = provider.embed_batch(["first", "second"])
    assert len(vectors) == 2
    assert len(vectors[0]) == 768
    assert vectors[1][0] == 0.2


def test_rejects_wrong_embedding_dimension():
    """Dimension mismatch raises EmbeddingProviderError."""
    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"embeddings": [[0.1] * 384]})

    provider = _make_provider(handler)
    with pytest.raises(EmbeddingProviderError, match="768-dimensional"):
        provider.embed("test claim")


def test_handles_http_error_status():
    """Non-200 HTTP responses raise EmbeddingProviderError."""
    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(500, text="model not found")

    provider = _make_provider(handler)
    with pytest.raises(EmbeddingProviderError, match="HTTP 500"):
        provider.embed("test claim")


def test_handles_connection_error_and_timeout():
    """Connection errors and timeouts are wrapped in EmbeddingProviderError."""
    def conn_error_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused", request=request)

    conn_provider = _make_provider(conn_error_handler)
    with pytest.raises(EmbeddingProviderError, match="Failed to connect"):
        conn_provider.embed("test claim")

    def timeout_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("timed out", request=request)

    timeout_provider = _make_provider(timeout_handler)
    with pytest.raises(EmbeddingProviderError, match="timed out"):
        timeout_provider.embed("test claim")


def test_handles_invalid_json_and_malformed_payload():
    """Invalid JSON or missing embeddings key raises EmbeddingProviderError."""
    def bad_json(_: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=b"not-json")

    with pytest.raises(EmbeddingProviderError, match="invalid JSON"):
        _make_provider(bad_json).embed("test claim")

    def missing_key(_: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"model": "nomic-embed-text"})

    with pytest.raises(EmbeddingProviderError, match="embeddings"):
        _make_provider(missing_key).embed("test claim")


def test_rejects_empty_input_without_http_call():
    """Empty or whitespace-only text raises EmbeddingProviderError."""
    def fail_if_called(_: httpx.Request) -> httpx.Response:
        raise AssertionError("HTTP request should not be made for empty input")

    provider = _make_provider(fail_if_called)
    with pytest.raises(EmbeddingProviderError, match="empty"):
        provider.embed("   ")


@pytest.mark.parametrize("bad_token", ["NaN", "Infinity", "-Infinity"])
def test_rejects_nan_and_infinite_embedding_values(bad_token: str):
    """NaN and infinite float values in embeddings raise EmbeddingProviderError."""
    tail = ", ".join(["0.1"] * 767)
    raw_body = f'{{"embeddings": [[{bad_token}, {tail}]]}}'.encode("utf-8")

    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=raw_body)

    provider = _make_provider(handler)
    with pytest.raises(EmbeddingProviderError, match="non-finite"):
        provider.embed("test claim")


def test_embed_batch_splits_requests_by_batch_size_and_preserves_order():
    """embed_batch() chunks large inputs by batch_size and preserves vector order."""
    observed_batches: list[list[str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode())
        batch_input = body["input"]
        if isinstance(batch_input, str):
            batch_input = [batch_input]
        observed_batches.append(batch_input)

        vectors = [[float(int(item.split("-")[1]))] + [0.0] * 767 for item in batch_input]
        return httpx.Response(200, json={"embeddings": vectors})

    provider = _make_provider(handler, batch_size=2)
    texts = ["item-0", "item-1", "item-2", "item-3", "item-4"]

    vectors = provider.embed_batch(texts)

    assert observed_batches == [
        ["item-0", "item-1"],
        ["item-2", "item-3"],
        ["item-4"],
    ]
    assert [v[0] for v in vectors] == [0.0, 1.0, 2.0, 3.0, 4.0]


def test_rejects_non_positive_batch_size():
    """batch_size <= 0 raises ValueError."""
    with pytest.raises(ValueError, match="batch size"):
        _make_provider(lambda _: httpx.Response(200), batch_size=0)
