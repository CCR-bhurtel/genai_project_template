"""Pure-ASGI security middleware (no response buffering, so SSE streams are untouched)."""

from __future__ import annotations

import json
import time
from collections.abc import Callable

from starlette.middleware.trustedhost import TrustedHostMiddleware
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from genai_platform.domain.ports.telemetry import MetricsPort

OPS_PATHS = frozenset({"/livez", "/readyz", "/metrics"})


class TrustedHostExceptOpsMiddleware:
    """Host-header allowlist for client traffic. Kubelet probes and Prometheus scrapes address
    the pod IP, so the ops endpoints (which expose no tenant data) bypass the check; keep
    ``/metrics`` off the public ingress and reachable only via NetworkPolicy."""

    def __init__(self, app: ASGIApp, *, allowed_hosts: list[str]) -> None:
        self.app = app
        self._checked = TrustedHostMiddleware(app, allowed_hosts=allowed_hosts)

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] == "http" and scope["path"] in OPS_PATHS:
            await self.app(scope, receive, send)
            return
        await self._checked(scope, receive, send)


class SecurityHeadersMiddleware:
    """OWASP baseline headers. The API serves JSON/SSE only, so the CSP can be maximally strict
    (docs pages get a relaxed policy because Swagger UI loads its own assets)."""

    def __init__(self, app: ASGIApp, *, hsts_seconds: int = 31_536_000) -> None:
        self.app = app
        self._hsts = hsts_seconds

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        is_docs = scope["path"] in ("/docs", "/redoc", "/docs/oauth2-redirect")

        async def send_with_headers(message: Message) -> None:
            if message["type"] == "http.response.start":
                headers = message.setdefault("headers", [])
                present = {k.lower() for k, _ in headers}
                extra = [
                    (b"x-content-type-options", b"nosniff"),
                    (b"x-frame-options", b"DENY"),
                    (b"referrer-policy", b"no-referrer"),
                    (b"permissions-policy", b"camera=(), microphone=(), geolocation=()"),
                    (b"cross-origin-opener-policy", b"same-origin"),
                    (b"cache-control", b"no-store"),
                ]
                if not is_docs:
                    extra.append((b"content-security-policy", b"default-src 'none'; frame-ancestors 'none'"))
                if self._hsts and scope.get("scheme") == "https":
                    extra.append((b"strict-transport-security", f"max-age={self._hsts}; includeSubDomains".encode()))
                headers.extend((k, v) for k, v in extra if k not in present)
            await send(message)

        await self.app(scope, receive, send_with_headers)


class BodySizeLimitMiddleware:
    """Reject oversized bodies early (declared Content-Length) and while streaming (chunked)."""

    def __init__(
        self, app: ASGIApp, *, max_bytes: int, upload_max_bytes: int, upload_paths: tuple[str, ...] = ()
    ) -> None:
        self.app = app
        self._max = max_bytes
        self._upload_max = upload_max_bytes
        self._upload_paths = upload_paths

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        limit = self._upload_max if scope["path"].startswith(self._upload_paths) else self._max
        for k, v in scope.get("headers", []):
            if k == b"content-length" and v.isdigit() and int(v) > limit:
                await _reject(send, limit)
                return
        seen = 0

        async def limited_receive() -> Message:
            nonlocal seen
            message = await receive()
            if message["type"] == "http.request":
                seen += len(message.get("body", b""))
                if seen > limit:
                    raise _TooLarge
            return message

        try:
            await self.app(scope, limited_receive, send)
        except _TooLarge:
            await _reject(send, limit)


class _TooLarge(Exception):
    pass


async def _reject(send: Send, limit: int) -> None:
    body = json.dumps(
        {"error": {"code": "payload_too_large", "message": f"body exceeds {limit} bytes", "retryable": False}}
    ).encode()
    await send({"type": "http.response.start", "status": 413, "headers": [(b"content-type", b"application/json")]})
    await send({"type": "http.response.body", "body": body})


class HttpMetricsMiddleware:
    """RED metrics per route template (bounded cardinality: never the raw path)."""

    def __init__(self, app: ASGIApp, *, metrics: Callable[[], MetricsPort | None]) -> None:
        self.app = app
        self._metrics = metrics

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http" or scope["path"] in ("/metrics", "/livez", "/readyz"):
            await self.app(scope, receive, send)
            return
        started = time.perf_counter()
        status = 500

        async def capture(message: Message) -> None:
            nonlocal status
            if message["type"] == "http.response.start":
                status = int(message["status"])
            await send(message)

        try:
            await self.app(scope, receive, capture)
        finally:
            metrics = self._metrics()
            if metrics is not None:
                route = scope.get("route")
                template = getattr(route, "path", "unmatched")
                tags = {"route": template, "method": scope["method"], "status": f"{status // 100}xx"}
                metrics.increment("http.requests", tags=tags)
                metrics.observe("http.duration_seconds", time.perf_counter() - started, tags=tags)
