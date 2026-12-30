"""Typed domain errors.

Every error carries a stable ``code`` (safe to return to clients and to use as a metric label)
and a ``retryable`` flag consumed by the retry policy and circuit breaker. Adapters translate
vendor exceptions into these types so that application code never inspects SDK errors.
"""

from __future__ import annotations


class DomainError(Exception):
    """Base error with an explicit retryability classification."""

    code: str = "domain_error"
    retryable: bool = False

    def __init__(self, message: str = "", *, code: str | None = None) -> None:
        super().__init__(message or self.__class__.__name__)
        if code is not None:
            self.code = code


class RetryableError(DomainError):
    """Transient failure: the same request may succeed later."""

    code = "retryable_error"
    retryable = True


class TerminalError(DomainError):
    """Permanent failure: retrying the same request will not help."""

    code = "terminal_error"
    retryable = False


# --- Provider / transport -------------------------------------------------------------------


class ProviderError(RetryableError):
    """Upstream provider failure (5xx, connection reset, overloaded)."""

    code = "provider_error"

    def __init__(
        self,
        message: str = "",
        *,
        provider: str = "",
        status_code: int | None = None,
        retry_after_seconds: float | None = None,
    ) -> None:
        super().__init__(message)
        self.provider = provider
        self.status_code = status_code
        self.retry_after_seconds = retry_after_seconds


class ProviderRateLimited(ProviderError):
    """Provider returned 429; ``retry_after_seconds`` is honored by the retry policy."""

    code = "provider_rate_limited"


class ProviderRejected(TerminalError):
    """Provider rejected the request (4xx other than 408/409/429): do not retry."""

    code = "provider_rejected"


class ConnectTimeout(RetryableError):
    code = "connect_timeout"


class FirstTokenTimeout(RetryableError):
    """No first token within the TTFT deadline."""

    code = "ttft_timeout"


class ReadTimeout(RetryableError):
    """Gap between two streamed chunks exceeded the read deadline."""

    code = "read_timeout"


class DeadlineExceeded(TerminalError):
    """The request's total deadline elapsed; never retried."""

    code = "deadline_exceeded"


class CircuitOpen(RetryableError):
    code = "circuit_open"

    def __init__(self, key: str, retry_after_seconds: float) -> None:
        super().__init__(f"circuit open for {key}")
        self.key = key
        self.retry_after_seconds = retry_after_seconds


class BulkheadFull(RetryableError):
    code = "bulkhead_full"


# --- Coordination -------------------------------------------------------------------------


class LeaseLost(TerminalError):
    """The worker no longer owns the lease (expired or taken over). Stop writing immediately."""

    code = "lease_lost"


class StaleFencingToken(TerminalError):
    """A write carried a fencing token older than one already observed: split-brain blocked."""

    code = "stale_fencing_token"


class QuotaExceeded(RetryableError):
    """Tenant RPM/TPM quota exhausted."""

    code = "quota_exceeded"

    def __init__(self, message: str = "", *, retry_after_seconds: float = 1.0) -> None:
        super().__init__(message)
        self.retry_after_seconds = retry_after_seconds


class BudgetExceeded(TerminalError):
    code = "budget_exceeded"


class Unauthenticated(TerminalError):
    """Missing, malformed, expired or unverifiable credentials."""

    code = "unauthenticated"


class GuardrailBlocked(TerminalError):
    """An AI-security guardrail blocked the request or response. ``categories`` are safe to return."""

    code = "guardrail_blocked"

    def __init__(self, message: str = "", *, stage: str = "", categories: tuple[str, ...] = ()) -> None:
        super().__init__(message or f"blocked by guardrails at {stage}")
        self.stage = stage
        self.categories = categories


class Conflict(TerminalError):
    """State precondition failed (e.g. approving an already-decided request)."""

    code = "conflict"


class AccessDenied(TerminalError):
    code = "access_denied"


class NotFound(TerminalError):
    code = "not_found"


class ConfigurationError(TerminalError):
    code = "configuration_error"


class ContextWindowExceeded(TerminalError):
    code = "context_window_exceeded"
