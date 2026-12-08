
"""Secure HTTPX-based webpage fetching with SSRF protection."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
import ipaddress
import math
import re
import socket
import time
from urllib.parse import urljoin, urlsplit, urlunsplit

import httpx
import idna

from app.core.config import settings


ALLOWED_SCHEMES = frozenset({"http", "https"})
ALLOWED_CONTENT_TYPES = frozenset(
    {"text/html", "application/xhtml+xml"}
)
REDIRECT_STATUS_CODES = frozenset({301, 302, 303, 307, 308})

MAX_URL_LENGTH = 2048
DEFAULT_MAX_TOTAL_DURATION_SECONDS = 60.0

INVALID_PERCENT_ESCAPE = re.compile(r"%(?![0-9a-fA-F]{2})")


class WebFetchError(Exception):
    """Base exception for webpage fetching errors."""


class InvalidURLError(WebFetchError):
    """Raised when a URL is malformed or violates URL policy."""


class BlockedDestinationError(WebFetchError):
    """Raised when a destination is not publicly routable."""


class FetchFailedError(WebFetchError):
    """Raised when fetching fails."""


class UnsupportedContentError(WebFetchError):
    """Raised when the response is unsupported or too large."""


@dataclass(frozen=True)
class WebFetchResult:
    """Structured result of a successful webpage fetch."""

    requested_url: str
    final_url: str
    status_code: int
    content_type: str
    headers: dict[str, str]
    html: str


DNSResolver = Callable[[str, int], list[str] | tuple[str, ...]]


def default_dns_resolver(hostname: str, port: int) -> list[str]:
    """Resolve a hostname using the system DNS resolver."""

    infos = socket.getaddrinfo(
        hostname,
        port,
        family=socket.AF_UNSPEC,
        type=socket.SOCK_STREAM,
        proto=socket.IPPROTO_TCP,
    )

    addresses: list[str] = []

    for info in infos:
        sockaddr = info[4]

        if not sockaddr or not isinstance(sockaddr[0], str):
            continue

        address = sockaddr[0].split("%", 1)[0]

        if address not in addresses:
            addresses.append(address)

    return addresses


def _is_public_ip(ip_str: str) -> bool:
    """Return True only for globally routable IP addresses."""

    if not isinstance(ip_str, str):
        return False

    try:
        ip = ipaddress.ip_address(ip_str)
    except ValueError:
        return False

    if isinstance(ip, ipaddress.IPv6Address):
        if ip.ipv4_mapped is not None:
            return _is_public_ip(str(ip.ipv4_mapped))

    return (
        ip.is_global
        and not ip.is_private
        and not ip.is_loopback
        and not ip.is_link_local
        and not ip.is_multicast
        and not ip.is_reserved
        and not ip.is_unspecified
    )


def _normalize_hostname(hostname: str) -> str:
    """Normalize a hostname to validated ASCII IDNA form."""

    hostname = hostname.rstrip(".").lower()

    if not hostname or "%" in hostname:
        raise InvalidURLError("URL contains an invalid hostname.")

    try:
        ascii_hostname = idna.encode(
            hostname,
            uts46=True,
            std3_rules=True,
        ).decode("ascii").lower()
    except idna.IDNAError as exc:
        raise InvalidURLError(
            "URL contains an invalid hostname."
        ) from exc

    if len(ascii_hostname) > 253:
        raise InvalidURLError("URL hostname is too long.")

    return ascii_hostname


def _normalize_and_validate_url(
    url: str,
) -> tuple[str, str, str, int, str]:
    """Validate and normalize a URL.

    Returns:
        normalized_url, scheme, hostname, effective_port, host_header
    """

    if not isinstance(url, str) or not url.strip():
        raise InvalidURLError(
            "A valid HTTP or HTTPS URL must be provided."
        )

    if len(url) > MAX_URL_LENGTH:
        raise InvalidURLError(
            "URL exceeds the maximum allowed length."
        )

    if any(ch.isspace() or ord(ch) < 32 for ch in url):
        raise InvalidURLError(
            "URL contains invalid whitespace or control characters."
        )

    if "\\" in url:
        raise InvalidURLError(
            "URL contains an invalid backslash character."
        )

    if INVALID_PERCENT_ESCAPE.search(url):
        raise InvalidURLError(
            "URL contains an invalid percent escape."
        )

    try:
        parsed = urlsplit(url)
        scheme = parsed.scheme.lower()

        if scheme not in ALLOWED_SCHEMES:
            raise InvalidURLError(
                "Only HTTP and HTTPS URLs are supported."
            )

        if not parsed.netloc:
            raise InvalidURLError("URL must include a hostname.")

        if parsed.username is not None or parsed.password is not None:
            raise InvalidURLError(
                "Embedded URL credentials are not permitted."
            )

        raw_hostname = parsed.hostname

        if not raw_hostname:
            raise InvalidURLError("URL must include a hostname.")

        port = parsed.port

    except ValueError as exc:
        raise InvalidURLError("URL is malformed or has an invalid port.") from exc

    if port is not None and not 1 <= port <= 65535:
        raise InvalidURLError("URL port is invalid.")

    try:
        literal_ip = ipaddress.ip_address(raw_hostname)
        hostname = str(literal_ip)
    except ValueError:
        hostname = _normalize_hostname(raw_hostname)

    if hostname == "localhost" or hostname.endswith(".localhost"):
        raise BlockedDestinationError(
            "Target destination is not permitted."
        )

    try:
        ipaddress.ip_address(hostname)
    except ValueError:
        pass
    else:
        if not _is_public_ip(hostname):
            raise BlockedDestinationError(
                "Target destination is not permitted."
            )

    effective_port = (
        port if port is not None else (443 if scheme == "https" else 80)
    )

    host_header = f"[{hostname}]" if ":" in hostname else hostname

    if port is not None:
        host_header = f"{host_header}:{port}"

    normalized_url = urlunsplit(
        (
            scheme,
            host_header,
            parsed.path or "/",
            parsed.query,
            "",
        )
    )

    return (
        normalized_url,
        scheme,
        hostname,
        effective_port,
        host_header,
    )


def _build_pinned_url(
    scheme: str,
    pinned_ip: str,
    port: int,
    original_url: str,
) -> str:
    """Build a URL whose network destination is the validated IP."""

    parsed = urlsplit(original_url)
    ip = ipaddress.ip_address(pinned_ip)

    ip_host = (
        f"[{ip}]"
        if isinstance(ip, ipaddress.IPv6Address)
        else str(ip)
    )

    default_port = 443 if scheme == "https" else 80

    netloc = (
        ip_host
        if port == default_port
        else f"{ip_host}:{port}"
    )

    return urlunsplit(
        (
            scheme,
            netloc,
            parsed.path or "/",
            parsed.query,
            "",
        )
    )


class WebFetcher:
    """Fetch publicly accessible HTML pages with destination pinning.

    The total duration setting is a cooperative processing budget.
    It is checked between blocking operations, not a hard wall-clock
    cancellation mechanism. HTTPX connect/read timeouts still apply.
    """

    def __init__(
        self,
        connect_timeout: float | None = None,
        read_timeout: float | None = None,
        max_response_bytes: int | None = None,
        max_redirects: int | None = None,
        dns_resolver: DNSResolver | None = None,
        transport: httpx.BaseTransport | None = None,
        max_total_duration_seconds: float = (
            DEFAULT_MAX_TOTAL_DURATION_SECONDS
        ),
    ) -> None:
        self.connect_timeout = (
            connect_timeout
            if connect_timeout is not None
            else settings.web_fetch_connect_timeout_seconds
        )

        self.read_timeout = (
            read_timeout
            if read_timeout is not None
            else settings.web_fetch_read_timeout_seconds
        )

        self.max_response_bytes = (
            max_response_bytes
            if max_response_bytes is not None
            else settings.web_fetch_max_response_bytes
        )

        self.max_redirects = (
            max_redirects
            if max_redirects is not None
            else settings.web_fetch_max_redirects
        )

        self.max_total_duration_seconds = max_total_duration_seconds

        self._validate_configuration()

        self.dns_resolver = dns_resolver or default_dns_resolver
        self.transport = transport

    def _validate_configuration(self) -> None:
        """Reject invalid operational configuration."""

        for name, value in (
            ("connect_timeout", self.connect_timeout),
            ("read_timeout", self.read_timeout),
            (
                "max_total_duration_seconds",
                self.max_total_duration_seconds,
            ),
        ):
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
                or value <= 0
            ):
                raise ValueError(
                    f"{name} must be a positive finite number."
                )

        if (
            isinstance(self.max_response_bytes, bool)
            or not isinstance(self.max_response_bytes, int)
            or self.max_response_bytes <= 0
        ):
            raise ValueError(
                "Maximum response size must be a positive integer."
            )

        if (
            isinstance(self.max_redirects, bool)
            or not isinstance(self.max_redirects, int)
            or self.max_redirects < 0
        ):
            raise ValueError(
                "Maximum redirects must be a non-negative integer."
            )

    def _check_deadline(self, deadline: float) -> None:
        """Stop processing when the duration budget expires."""

        if time.monotonic() >= deadline:
            raise FetchFailedError(
                "Maximum webpage fetch duration exceeded."
            )

    def fetch(self, url: str) -> WebFetchResult:
        """Validate, securely fetch, and return an HTML webpage."""

        requested_url = url

        (
            current_url,
            scheme,
            hostname,
            port,
            host_header,
        ) = _normalize_and_validate_url(url)

        deadline = (
            time.monotonic() + self.max_total_duration_seconds
        )

        visited: set[str] = set()
        redirects_followed = 0

        timeout = httpx.Timeout(
            connect=self.connect_timeout,
            read=self.read_timeout,
            write=self.connect_timeout,
            pool=self.connect_timeout,
        )

        client_kwargs = {
            "timeout": timeout,
            "follow_redirects": False,
            "trust_env": False,
        }

        if self.transport is not None:
            client_kwargs["transport"] = self.transport

        with httpx.Client(**client_kwargs) as client:
            while True:
                self._check_deadline(deadline)

                if current_url in visited:
                    raise FetchFailedError("Redirect loop detected.")

                visited.add(current_url)

                pinned_ip = self._resolve_and_validate_host(
                    hostname,
                    port,
                )

                self._check_deadline(deadline)

                pinned_url = _build_pinned_url(
                    scheme,
                    pinned_ip,
                    port,
                    current_url,
                )

                headers = {
                    "Host": host_header,
                    "Accept": "text/html,application/xhtml+xml",
                    "User-Agent": "VeriDoc/1.0",
                }

                # TCP connects to the pinned IP.
                # HTTPS retains the original hostname for SNI
                # and certificate hostname verification.
                extensions = (
                    {"sni_hostname": hostname}
                    if scheme == "https"
                    else {}
                )

                try:
                    with client.stream(
                        "GET",
                        pinned_url,
                        headers=headers,
                        extensions=extensions,
                    ) as response:
                        self._check_deadline(deadline)

                        if response.status_code in REDIRECT_STATUS_CODES:
                            if redirects_followed >= self.max_redirects:
                                raise FetchFailedError(
                                    "Too many redirects."
                                )

                            location = response.headers.get("location")

                            if not location or not location.strip():
                                raise FetchFailedError(
                                    "Redirect response is missing "
                                    "a target location."
                                )

                            next_url = urljoin(
                                current_url,
                                location.strip(),
                            )

                            (
                                current_url,
                                scheme,
                                hostname,
                                port,
                                host_header,
                            ) = _normalize_and_validate_url(next_url)

                            # Do not forward cookies across redirects.
                            client.cookies.clear()

                            redirects_followed += 1
                            continue

                        # Web ingestion requires a complete HTML response.
                        if response.status_code != 200:
                            raise FetchFailedError(
                                "Remote server returned HTTP "
                                f"{response.status_code}."
                            )

                        raw_content_type = response.headers.get(
                            "content-type",
                            "",
                        )

                        media_type = (
                            raw_content_type.split(";", 1)[0]
                            .strip()
                            .lower()
                        )

                        if media_type not in ALLOWED_CONTENT_TYPES:
                            raise UnsupportedContentError(
                                "Only HTML documents are supported."
                            )

                        content_length = response.headers.get(
                            "content-length"
                        )

                        if content_length is not None:
                            try:
                                declared_size = int(content_length)
                            except ValueError as exc:
                                raise UnsupportedContentError(
                                    "Response has an invalid "
                                    "Content-Length header."
                                ) from exc

                            if (
                                declared_size < 0
                                or declared_size > self.max_response_bytes
                            ):
                                raise UnsupportedContentError(
                                    "Response exceeds maximum "
                                    "allowed size."
                                )

                        chunks: list[bytes] = []
                        total_bytes = 0

                        # iter_bytes() yields decoded content.
                        # The limit therefore applies after decompression.
                        for chunk in response.iter_bytes():
                            self._check_deadline(deadline)

                            total_bytes += len(chunk)

                            if total_bytes > self.max_response_bytes:
                                raise UnsupportedContentError(
                                    "Response exceeds maximum "
                                    "allowed size."
                                )

                            chunks.append(chunk)

                        self._check_deadline(deadline)

                        body = b"".join(chunks)

                        try:
                            encoding = response.encoding or "utf-8"
                            html = body.decode(
                                encoding,
                                errors="replace",
                            )
                        except LookupError:
                            html = body.decode(
                                "utf-8",
                                errors="replace",
                            )

                        return WebFetchResult(
                            requested_url=requested_url,
                            final_url=current_url,
                            status_code=response.status_code,
                            content_type=media_type,
                            headers={
                                key.lower(): value
                                for key, value in response.headers.items()
                            },
                            html=html,
                        )

                except WebFetchError:
                    raise

                except httpx.TimeoutException as exc:
                    raise FetchFailedError(
                        "Request timed out while fetching URL."
                    ) from exc

                except httpx.HTTPError as exc:
                    raise FetchFailedError(
                        "Failed to fetch the requested URL."
                    ) from exc

    def _resolve_and_validate_host(
        self,
        hostname: str,
        port: int,
    ) -> str:
        """Resolve and validate every DNS answer before connecting."""

        try:
            ipaddress.ip_address(hostname)
        except ValueError:
            pass
        else:
            if not _is_public_ip(hostname):
                raise BlockedDestinationError(
                    "Target destination is not permitted."
                )

            return hostname

        try:
            addresses = self.dns_resolver(hostname, port)
        except OSError as exc:
            raise FetchFailedError(
                "Failed to resolve the requested URL."
            ) from exc
        except Exception as exc:
            raise FetchFailedError(
                "DNS resolution failed unexpectedly."
            ) from exc

        # Validate the resolver's return type before checking its contents.
        if not isinstance(addresses, (list, tuple)):
            raise FetchFailedError(
                "DNS resolver returned an invalid response."
            )

        if not addresses:
            raise FetchFailedError(
                "Failed to resolve the requested URL."
            )

        validated_addresses: list[str] = []

        for address in addresses:
            if not _is_public_ip(address):
                raise BlockedDestinationError(
                    "Target destination is not permitted."
                )

            normalized_address = str(
                ipaddress.ip_address(address)
            )

            if normalized_address not in validated_addresses:
                validated_addresses.append(normalized_address)

        # Connect directly to a validated IP instead of resolving
        # the original hostname again during the connection.
        return validated_addresses[0]
