"""Translate HTTP/vendor failures into domain errors (the only place that inspects status codes)."""

from __future__ import annotations

from collections.abc import Mapping

from genai_platform.application.resilience.retry_jitter import parse_retry_after
from genai_platform.domain.errors import DomainError, ProviderError, ProviderRateLimited, ProviderRejected

RETRYABLE_STATUS = frozenset({408, 409, 425, 500, 502, 503, 504, 529})


def map_http_error(
    status: int, *, provider: str, headers: Mapping[str, str] | None = None, body: str = ""
) -> DomainError:
    retry_after = parse_retry_after((headers or {}).get("retry-after"))
    msg = f"{provider} HTTP {status}"  # provider bodies can echo confidential inputs
    if status == 429:
        return ProviderRateLimited(msg, provider=provider, status_code=status, retry_after_seconds=retry_after)
    if status in RETRYABLE_STATUS:
        return ProviderError(msg, provider=provider, status_code=status, retry_after_seconds=retry_after)
    return ProviderRejected(msg)
