
"""Tests for secure webpage fetching, SSRF protection, and connection pinning."""

import gzip

import httpx
import pytest

from app.services.web_fetcher import (
    BlockedDestinationError,
    FetchFailedError,
    InvalidURLError,
    UnsupportedContentError,
    WebFetcher,
)


PUBLIC_IP = "93.184.216.34"
SECOND_PUBLIC_IP = "93.184.216.35"


def public_dns(hostname: str, port: int) -> list[str]:
    return [PUBLIC_IP]


def mock_fetcher(
    handler,
    dns_resolver=public_dns,
    **kwargs,
) -> WebFetcher:
    return WebFetcher(
        dns_resolver=dns_resolver,
        transport=httpx.MockTransport(handler),
        **kwargs,
    )


# ---------------------------------------------------------------------------
# Successful fetching and connection pinning
# ---------------------------------------------------------------------------


def test_fetches_https_and_pins_connection_to_validated_ip():
    captured = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured.append(request)
        return httpx.Response(
            200,
            headers={"Content-Type": "text/html; charset=utf-8"},
            content=b"<html><body><p>Hello</p></body></html>",
        )

    fetcher = mock_fetcher(handler)

    result = fetcher.fetch("https://example.com/article?id=1")

    assert result.status_code == 200
    assert result.requested_url == "https://example.com/article?id=1"
    assert result.final_url == "https://example.com/article?id=1"
    assert result.content_type == "text/html"
    assert "Hello" in result.html

    request = captured[0]

    assert request.url.host == PUBLIC_IP
    assert request.headers["Host"] == "example.com"
    assert request.extensions["sni_hostname"] == "example.com"


def test_fetches_http_without_tls_sni():
    captured = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured.append(request)
        return httpx.Response(
            200,
            headers={"Content-Type": "text/html"},
            content=b"<html>HTTP page</html>",
        )

    fetcher = mock_fetcher(handler)

    result = fetcher.fetch("http://example.com/")

    assert result.status_code == 200
    assert result.final_url == "http://example.com/"
    assert captured[0].url.host == PUBLIC_IP
    assert captured[0].headers["Host"] == "example.com"
    assert "sni_hostname" not in captured[0].extensions


def test_normalizes_unicode_hostname_using_idna():
    resolved_hosts = []
    captured = []

    def dns(hostname: str, port: int) -> list[str]:
        resolved_hosts.append(hostname)
        return [PUBLIC_IP]

    def handler(request: httpx.Request) -> httpx.Response:
        captured.append(request)
        return httpx.Response(
            200,
            headers={"Content-Type": "text/html"},
            content=b"<html>Unicode domain</html>",
        )

    fetcher = mock_fetcher(handler, dns_resolver=dns)

    result = fetcher.fetch("https://bücher.example/")

    assert resolved_hosts == ["xn--bcher-kva.example"]
    assert result.requested_url == "https://bücher.example/"
    assert result.final_url == "https://xn--bcher-kva.example/"
    assert captured[0].headers["Host"] == "xn--bcher-kva.example"
    assert captured[0].extensions["sni_hostname"] == "xn--bcher-kva.example"


# ---------------------------------------------------------------------------
# URL validation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "bad_url",
    [
        "",
        "   ",
        "ftp://example.com/file",
        "file:///etc/passwd",
        "javascript:alert(1)",
        "https://user:pass@example.com/secret",
        "https://user@example.com/",
        "https:///missing-host",
        "https://example.com:99999/bad-port",
        "https://example.com/has space",
        "https://example.com/" + ("a" * 2040),
    ],
)
def test_rejects_invalid_urls(bad_url):
    fetcher = WebFetcher(dns_resolver=public_dns)

    with pytest.raises(InvalidURLError):
        fetcher.fetch(bad_url)


@pytest.mark.parametrize(
    "blocked_url",
    [
        "http://localhost/admin",
        "http://sub.localhost/admin",
        "http://127.0.0.1/",
        "http://10.0.0.1/",
        "http://172.16.0.1/",
        "http://192.168.1.1/",
        "http://169.254.169.254/latest/meta-data/",
        "http://0.0.0.0/",
        "http://[::1]/",
        "http://[fe80::1]/",
    ],
)
def test_blocks_localhost_and_non_public_ip_literals(blocked_url):
    fetcher = WebFetcher(dns_resolver=public_dns)

    with pytest.raises(BlockedDestinationError):
        fetcher.fetch(blocked_url)


# ---------------------------------------------------------------------------
# DNS validation and SSRF protection
# ---------------------------------------------------------------------------


def test_blocks_mixed_public_and_private_dns_answers():
    def mixed_dns(hostname: str, port: int) -> list[str]:
        return [PUBLIC_IP, "10.0.0.5"]

    fetcher = WebFetcher(
        dns_resolver=mixed_dns,
        transport=httpx.MockTransport(
            lambda request: httpx.Response(200)
        ),
    )

    with pytest.raises(BlockedDestinationError):
        fetcher.fetch("https://example.com/")


def test_rejects_empty_dns_response():
    def empty_dns(hostname: str, port: int) -> list[str]:
        return []

    fetcher = WebFetcher(dns_resolver=empty_dns)

    with pytest.raises(FetchFailedError, match="resolve"):
        fetcher.fetch("https://example.com/")


def test_rejects_malformed_dns_address():
    def malformed_dns(hostname: str, port: int) -> list[str]:
        return ["not-an-ip-address"]

    fetcher = WebFetcher(
        dns_resolver=malformed_dns,
        transport=httpx.MockTransport(
            lambda request: httpx.Response(200)
        ),
    )

    with pytest.raises(BlockedDestinationError):
        fetcher.fetch("https://example.com/")


def test_rejects_dns_response_containing_private_ipv6_address():
    def mixed_dns(hostname: str, port: int) -> list[str]:
        return [PUBLIC_IP, "fd00::1"]

    fetcher = WebFetcher(
        dns_resolver=mixed_dns,
        transport=httpx.MockTransport(
            lambda request: httpx.Response(200)
        ),
    )

    with pytest.raises(BlockedDestinationError):
        fetcher.fetch("https://example.com/")


def test_maps_dns_resolution_oserror_to_fetch_error():
    def failing_dns(hostname: str, port: int) -> list[str]:
        raise OSError("DNS resolution failed")

    fetcher = WebFetcher(dns_resolver=failing_dns)

    with pytest.raises(FetchFailedError, match="resolve"):
        fetcher.fetch("https://example.com/")


def test_uses_only_a_validated_dns_address_for_connection():
    addresses = [PUBLIC_IP, SECOND_PUBLIC_IP]
    captured = []

    def dns(hostname: str, port: int) -> list[str]:
        return addresses

    def handler(request: httpx.Request) -> httpx.Response:
        captured.append(request)
        return httpx.Response(
            200,
            headers={"Content-Type": "text/html"},
            content=b"<html>OK</html>",
        )

    fetcher = mock_fetcher(handler, dns_resolver=dns)

    fetcher.fetch("https://example.com/")

    assert captured[0].url.host == PUBLIC_IP


# ---------------------------------------------------------------------------
# Redirect validation
# ---------------------------------------------------------------------------


def test_blocks_redirect_to_private_destination():
    def dns(hostname: str, port: int) -> list[str]:
        if hostname == "public.example":
            return [PUBLIC_IP]

        return ["192.168.1.50"]

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            302,
            headers={"Location": "http://internal.example/secret"},
        )

    fetcher = mock_fetcher(handler, dns_resolver=dns)

    with pytest.raises(BlockedDestinationError):
        fetcher.fetch("https://public.example/start")


def test_validates_and_pins_cross_host_public_redirect():
    resolved_hosts = []
    captured = []

    def dns(hostname: str, port: int) -> list[str]:
        resolved_hosts.append(hostname)

        if hostname == "example.com":
            return [PUBLIC_IP]

        if hostname == "cdn.example.com":
            return [SECOND_PUBLIC_IP]

        raise AssertionError(f"Unexpected hostname: {hostname}")

    def handler(request: httpx.Request) -> httpx.Response:
        captured.append(request)

        if request.headers["Host"] == "example.com":
            return httpx.Response(
                302,
                headers={
                    "Location": "https://cdn.example.com/article"
                },
            )

        return httpx.Response(
            200,
            headers={"Content-Type": "text/html"},
            content=b"<html>Redirect successful</html>",
        )

    fetcher = mock_fetcher(handler, dns_resolver=dns)

    result = fetcher.fetch("https://example.com/start")

    assert result.status_code == 200
    assert result.final_url == "https://cdn.example.com/article"

    assert resolved_hosts == ["example.com", "cdn.example.com"]

    assert captured[0].url.host == PUBLIC_IP
    assert captured[0].headers["Host"] == "example.com"

    assert captured[1].url.host == SECOND_PUBLIC_IP
    assert captured[1].headers["Host"] == "cdn.example.com"


def test_allows_https_to_http_redirect_and_revalidates_destination():
    captured = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured.append(request)

        if request.url.scheme == "https":
            return httpx.Response(
                302,
                headers={"Location": "http://example.com/final"},
            )

        return httpx.Response(
            200,
            headers={"Content-Type": "text/html"},
            content=b"<html>HTTP destination</html>",
        )

    fetcher = mock_fetcher(handler)

    result = fetcher.fetch("https://example.com/start")

    assert result.status_code == 200
    assert result.final_url == "http://example.com/final"
    assert captured[1].url.scheme == "http"
    assert captured[1].url.host == PUBLIC_IP
    assert captured[1].headers["Host"] == "example.com"
    assert "sni_hostname" not in captured[1].extensions


def test_rejects_redirect_loops():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            302,
            headers={"Location": "https://example.com/a"},
        )

    fetcher = mock_fetcher(handler)

    with pytest.raises(FetchFailedError, match="loop"):
        fetcher.fetch("https://example.com/a")


def test_rejects_excessive_redirects():
    counter = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal counter
        counter += 1

        return httpx.Response(
            302,
            headers={
                "Location": f"https://example.com/step{counter}"
            },
        )

    fetcher = mock_fetcher(handler, max_redirects=2)

    with pytest.raises(FetchFailedError, match="Too many redirects"):
        fetcher.fetch("https://example.com/start")


def test_rejects_redirect_without_location_header():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(301)

    fetcher = mock_fetcher(handler)

    with pytest.raises(
        FetchFailedError,
        match="missing a target location",
    ):
        fetcher.fetch("https://example.com/start")


# ---------------------------------------------------------------------------
# Redirect cookie isolation
# ---------------------------------------------------------------------------


def test_does_not_forward_cookies_between_redirect_requests():
    captured = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured.append(request)

        if len(captured) == 1:
            return httpx.Response(
                302,
                headers={
                    "Location": "https://example.com/final",
                    "Set-Cookie": "session=secret; Path=/",
                },
            )

        return httpx.Response(
            200,
            headers={"Content-Type": "text/html"},
            content=b"<html>OK</html>",
        )

    fetcher = mock_fetcher(handler)

    fetcher.fetch("https://example.com/start")

    assert len(captured) == 2
    assert "cookie" not in captured[1].headers


# ---------------------------------------------------------------------------
# HTTP errors, timeouts and response validation
# ---------------------------------------------------------------------------


def test_converts_timeout_to_fetch_error():
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("timed out")

    fetcher = mock_fetcher(handler)

    with pytest.raises(FetchFailedError, match="timed out"):
        fetcher.fetch("https://example.com/")


@pytest.mark.parametrize("status_code", [400, 403, 404, 429, 500, 503])
def test_rejects_unsuccessful_http_status_codes(status_code):
    fetcher = mock_fetcher(
        lambda request: httpx.Response(status_code)
    )

    with pytest.raises(
        FetchFailedError,
        match=str(status_code),
    ):
        fetcher.fetch("https://example.com/")


def test_rejects_non_html_content():
    fetcher = mock_fetcher(
        lambda request: httpx.Response(
            200,
            headers={"Content-Type": "application/json"},
            content=b'{"message": "not HTML"}',
        )
    )

    with pytest.raises(UnsupportedContentError, match="HTML"):
        fetcher.fetch("https://example.com/")


def test_rejects_declared_response_size_above_limit():
    fetcher = mock_fetcher(
        lambda request: httpx.Response(
            200,
            headers={
                "Content-Type": "text/html",
                "Content-Length": "1000",
            },
            content=b"<html>OK</html>",
        ),
        max_response_bytes=100,
    )

    with pytest.raises(
        UnsupportedContentError,
        match="maximum allowed size",
    ):
        fetcher.fetch("https://example.com/")


def test_rejects_response_exceeding_limit_during_streaming():
    fetcher = mock_fetcher(
        lambda request: httpx.Response(
            200,
            headers={"Content-Type": "text/html"},
            content=b"<html><body>Too much content</body></html>",
        ),
        max_response_bytes=10,
    )

    with pytest.raises(
        UnsupportedContentError,
        match="maximum allowed size",
    ):
        fetcher.fetch("https://example.com/")


def test_enforces_size_limit_on_decompressed_response():
    original_content = b"A" * 1000
    compressed_content = gzip.compress(original_content)

    assert len(compressed_content) < len(original_content)

    fetcher = mock_fetcher(
        lambda request: httpx.Response(
            200,
            headers={
                "Content-Type": "text/html",
                "Content-Encoding": "gzip",
                "Content-Length": str(len(compressed_content)),
            },
            content=compressed_content,
        ),
        max_response_bytes=100,
    )

    with pytest.raises(
        UnsupportedContentError,
        match="maximum allowed size",
    ):
        fetcher.fetch("https://example.com/")


# ---------------------------------------------------------------------------
# Configuration validation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "kwargs",
    [
        {"connect_timeout": 0},
        {"connect_timeout": -1},
        {"connect_timeout": float("inf")},
        {"connect_timeout": float("nan")},
        {"connect_timeout": True},
        {"read_timeout": 0},
        {"read_timeout": -1},
        {"read_timeout": float("inf")},
        {"read_timeout": True},
        {"max_response_bytes": 0},
        {"max_response_bytes": -1},
        {"max_response_bytes": 1.5},
        {"max_response_bytes": True},
        {"max_redirects": -1},
        {"max_redirects": 1.5},
        {"max_redirects": True},
    ],
)
def test_rejects_invalid_configuration(kwargs):
    with pytest.raises(ValueError):
        WebFetcher(**kwargs)


def test_accepts_zero_redirect_limit():
    fetcher = WebFetcher(
        dns_resolver=public_dns,
        max_redirects=0,
    )

    assert fetcher.max_redirects == 0

# ---------------------------------------------------------------------------
# Additional edge-case and regression tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "bad_url",
    [
        "https://example.com\\@internal.example/",
        "https://example.com/%ZZ",
        "https://example.com/%",
    ],
)
def test_rejects_backslashes_and_malformed_percent_escapes(bad_url):
    fetcher = WebFetcher(dns_resolver=public_dns)

    with pytest.raises(InvalidURLError):
        fetcher.fetch(bad_url)


def test_rejects_invalid_dns_resolver_return_type():
    def invalid_dns(hostname: str, port: int):
        return None

    fetcher = mock_fetcher(
        lambda request: httpx.Response(200),
        dns_resolver=invalid_dns,
    )

    with pytest.raises(FetchFailedError):
        fetcher.fetch("https://example.com/")


def test_falls_back_to_utf8_for_unsupported_charset():
    fetcher = mock_fetcher(
        lambda request: httpx.Response(
            200,
            headers={
                "Content-Type": "text/html; charset=unsupported-charset"
            },
            content="<html><body>VeriDoc</body></html>".encode("utf-8"),
        )
    )

    result = fetcher.fetch("https://example.com/")

    assert "VeriDoc" in result.html


def test_rejects_invalid_total_duration_configuration():
    with pytest.raises(ValueError):
        WebFetcher(
            dns_resolver=public_dns,
            max_total_duration_seconds=0,
        )

    with pytest.raises(ValueError):
        WebFetcher(
            dns_resolver=public_dns,
            max_total_duration_seconds=float("inf"),
        )

    with pytest.raises(ValueError):
        WebFetcher(
            dns_resolver=public_dns,
            max_total_duration_seconds=float("nan"),
        )


def test_total_duration_deadline_is_checked_after_dns(monkeypatch):
    import app.services.web_fetcher as web_fetcher_module

    clock = [0.0]
    requests_made = []

    def fake_monotonic():
        return clock[0]

    def slow_dns(hostname: str, port: int) -> list[str]:
        clock[0] = 61.0
        return [PUBLIC_IP]

    def handler(request: httpx.Request) -> httpx.Response:
        requests_made.append(request)
        return httpx.Response(
            200,
            headers={"Content-Type": "text/html"},
            content=b"<html>Should not be fetched</html>",
        )

    monkeypatch.setattr(
        web_fetcher_module.time,
        "monotonic",
        fake_monotonic,
    )

    fetcher = mock_fetcher(
        handler,
        dns_resolver=slow_dns,
        max_total_duration_seconds=60.0,
    )

    with pytest.raises(FetchFailedError):
        fetcher.fetch("https://example.com/")

    assert requests_made == []
