"""FastAPI app factory: correlation/tenant middleware, domain-error mapping, routes."""

from __future__ import annotations

import uuid
from collections.abc import Awaitable, Callable

import structlog
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, PlainTextResponse, Response
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from genai_platform.adapters.inbound.http.fastapi.middleware import (
    BodySizeLimitMiddleware,
    HttpMetricsMiddleware,
    SecurityHeadersMiddleware,
    TrustedHostExceptOpsMiddleware,
)
from genai_platform.adapters.inbound.http.fastapi.routes import (
    admin,
    agents,
    approvals,
    chat,
    documents,
    evals,
    feedback,
    health,
    ingest,
    memory,
    privacy,
    rag,
    workflows,
)
from genai_platform.bootstrap.container import Container
from genai_platform.bootstrap.lifespan import DrainState, create_lifespan
from genai_platform.bootstrap.settings import Settings
from genai_platform.domain import errors as e
from genai_platform.domain.ports.telemetry import MetricsPort
from genai_platform.obs.logging import bind_request

log = structlog.get_logger("http")

HEALTH_PATHS = frozenset({"/livez", "/readyz"})


class RequestContextMiddleware:
    """Pure ASGI (does not buffer streaming bodies): request id, log context, in-flight count."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        headers = {k.decode().lower(): v.decode() for k, v in scope.get("headers", [])}
        request_id = headers.get("x-request-id") or uuid.uuid4().hex
        bind_request(request_id, headers.get("x-tenant-id"), headers.get("traceparent"))
        drain: DrainState | None = getattr(scope["app"].state, "drain", None)
        tracked = drain is not None and scope["path"] not in HEALTH_PATHS

        async def send_with_id(message: Message) -> None:
            if message["type"] == "http.response.start":
                message.setdefault("headers", []).append((b"x-request-id", request_id.encode()))
            await send(message)

        if tracked:
            assert drain is not None
            drain.enter()
        try:
            await self.app(scope, receive, send_with_id)
        finally:
            if tracked:
                assert drain is not None
                drain.exit()


STATUS: list[tuple[type[e.DomainError], int]] = [
    (e.Unauthenticated, 401),
    (e.GuardrailBlocked, 422),
    (e.Conflict, 409),
    (e.QuotaExceeded, 429),
    (e.ProviderRateLimited, 503),
    (e.CircuitOpen, 503),
    (e.BulkheadFull, 503),
    (e.AccessDenied, 403),
    (e.NotFound, 404),
    (e.ContextWindowExceeded, 413),
    (e.DeadlineExceeded, 504),
    (e.FirstTokenTimeout, 504),
    (e.ReadTimeout, 504),
    (e.ConnectTimeout, 504),
    (e.ProviderRejected, 502),
    (e.ProviderError, 502),
    (e.BudgetExceeded, 402),
    (e.ConfigurationError, 500),
]


def status_for(exc: e.DomainError) -> int:
    for cls, code in STATUS:
        if isinstance(exc, cls):
            return code
    return 503 if exc.retryable else 500


async def domain_error_handler(request: Request, exc: Exception) -> JSONResponse:
    assert isinstance(exc, e.DomainError)
    status = status_for(exc)
    headers = {}
    retry_after = getattr(exc, "retry_after_seconds", None)
    if retry_after:
        headers["Retry-After"] = str(max(1, round(retry_after)))
    if status == 401:
        headers["WWW-Authenticate"] = 'Bearer error="invalid_token"'
    error: dict[str, object] = {"code": exc.code, "message": str(exc), "retryable": exc.retryable}
    if isinstance(exc, e.GuardrailBlocked):
        error["categories"] = list(exc.categories)  # categories only, never the offending text
    if status >= 500 and isinstance(exc, e.ConfigurationError):
        log.error("configuration_error", error=str(exc))
        error["message"] = "internal configuration error"  # do not leak config details
    return JSONResponse(status_code=status, content={"error": error}, headers=headers)


async def unhandled_error_handler(request: Request, exc: Exception) -> JSONResponse:
    """Never leak stack traces or internals; the request id links the client report to logs."""
    log.exception("unhandled_error", path=request.url.path, error_type=type(exc).__name__)
    return JSONResponse(
        status_code=500, content={"error": {"code": "internal", "message": "internal error", "retryable": False}}
    )


def create_app(
    container: Container | None = None,
    *,
    container_factory: Callable[[], Awaitable[Container]] | None = None,
    settings: Settings | None = None,
) -> FastAPI:
    if settings is None and container is not None:
        settings = container.settings
    if settings is None:
        from genai_platform.bootstrap.settings import load_settings

        settings = load_settings()
    if container is None and container_factory is None:
        # One source of truth: the container must be built from the same settings as the HTTP layer.
        resolved = settings

        async def container_factory() -> Container:
            from genai_platform.bootstrap.container import build_container

            return await build_container(resolved)

    h = settings.http
    docs = h.expose_docs
    app = FastAPI(
        title="GenAI Platform",
        version="0.1.0",
        lifespan=create_lifespan(container_factory),
        docs_url="/docs" if docs else None,
        redoc_url=None,
        openapi_url="/openapi.json" if docs else None,
    )
    if container is not None:
        app.state.container = container
    app.state.drain = DrainState()

    def current_metrics() -> MetricsPort | None:
        c = getattr(app.state, "container", None)
        return c.ports.metrics if c is not None else None

    # Order: last added = outermost. Request context outermost so every response has an id.
    app.add_middleware(HttpMetricsMiddleware, metrics=current_metrics)
    app.add_middleware(
        BodySizeLimitMiddleware,
        max_bytes=h.max_body_bytes,
        upload_max_bytes=h.max_upload_bytes,
        upload_paths=("/v1/documents",),
    )
    if h.cors_origins:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=h.cors_origins,
            allow_credentials=h.cors_allow_credentials,
            allow_methods=["GET", "POST", "PUT", "DELETE"],
            allow_headers=["authorization", "content-type", "x-request-id", "idempotency-key"],
            max_age=600,
        )
    if h.trusted_hosts != ["*"]:
        app.add_middleware(TrustedHostExceptOpsMiddleware, allowed_hosts=[*h.trusted_hosts, "localhost", "127.0.0.1"])
    if h.security_headers:
        app.add_middleware(SecurityHeadersMiddleware, hsts_seconds=h.hsts_seconds)
    app.add_middleware(RequestContextMiddleware)
    app.add_exception_handler(e.DomainError, domain_error_handler)
    app.add_exception_handler(Exception, unhandled_error_handler)
    for module in (
        health,
        chat,
        rag,
        agents,
        approvals,
        ingest,
        documents,
        feedback,
        memory,
        privacy,
        admin,
        evals,
        workflows,
    ):
        app.include_router(module.router)

    if h.metrics_endpoint:

        @app.get("/metrics", include_in_schema=False)
        async def metrics() -> Response:
            c = getattr(app.state, "container", None)
            render = getattr(c.ports.metrics, "render", None) if c is not None else None
            if render is None:
                return PlainTextResponse("# metrics adapter is not prometheus\n", status_code=404)
            body, content_type = render()
            return Response(content=body, media_type=content_type)

    return app


def create_default_app() -> FastAPI:
    """``uvicorn genai_platform.adapters.inbound.http.fastapi.app:create_default_app --factory``."""
    from genai_platform.bootstrap.settings import load_settings
    from genai_platform.obs.logging import configure_logging

    settings = load_settings()
    configure_logging(
        level=settings.app.log_level,
        json=settings.app.log_json,
        redact_fields=settings.redaction.fields,
        redact_patterns=settings.redaction.patterns,
    )

    async def factory() -> Container:
        from genai_platform.bootstrap.container import build_container

        return await build_container(settings)

    return create_app(container_factory=factory, settings=settings)
