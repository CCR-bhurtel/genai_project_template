"""structlog JSON logging with secret/PII redaction and request/trace correlation."""

from __future__ import annotations

import logging
import re
from collections.abc import Iterable, MutableMapping
from typing import Any

import structlog

DEFAULT_PATTERNS = (
    r"sk-[A-Za-z0-9_\-]{16,}",  # OpenAI-style keys
    r"sk-ant-[A-Za-z0-9_\-]{16,}",  # Anthropic keys
    r"AKIA[0-9A-Z]{16}",  # AWS access key ids
    r"(?i)bearer\s+[A-Za-z0-9._\-]+",  # bearer tokens
    r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}",  # emails (PII)
)
REDACTED = "[REDACTED]"


_LEADING_FLAGS = re.compile(r"^\(\?([aiLmsux]+)\)")


def _scoped(pattern: str) -> str:
    """Wrap one pattern for alternation. A leading global flag such as ``(?i)`` is illegal once
    the pattern is no longer at the start, so it becomes a scoped group: ``(?i:...)``."""
    m = _LEADING_FLAGS.match(pattern)
    if m:
        return f"(?{m.group(1)}:{pattern[m.end() :]})"
    return f"(?:{pattern})"


class Redactor:
    def __init__(self, fields: Iterable[str], patterns: Iterable[str] = ()) -> None:
        self._fields = tuple(f.lower() for f in fields)
        self._re = re.compile("|".join(_scoped(p) for p in (*DEFAULT_PATTERNS, *patterns)))

    def _scrub(self, value: Any) -> Any:
        if isinstance(value, str):
            return self._re.sub(REDACTED, value)
        if isinstance(value, dict):
            return {k: (REDACTED if self._sensitive(k) else self._scrub(v)) for k, v in value.items()}
        if isinstance(value, list | tuple):
            return type(value)(self._scrub(v) for v in value)
        return value

    def _sensitive(self, key: Any) -> bool:
        k = str(key).lower()
        return any(f in k for f in self._fields)

    def __call__(self, _: Any, __: str, event: MutableMapping[str, Any]) -> MutableMapping[str, Any]:
        for key in list(event):
            event[key] = REDACTED if self._sensitive(key) else self._scrub(event[key])
        return event


def configure_logging(
    *, level: str = "INFO", json: bool = True, redact_fields: Iterable[str] = (), redact_patterns: Iterable[str] = ()
) -> None:
    logging.basicConfig(level=level.upper(), format="%(message)s")
    renderer: Any = structlog.processors.JSONRenderer() if json else structlog.dev.ConsoleRenderer()
    structlog.configure(
        processors=[
            structlog.contextvars.merge_contextvars,
            structlog.processors.add_log_level,
            structlog.processors.TimeStamper(fmt="iso", utc=True),
            Redactor(redact_fields, redact_patterns),
            structlog.processors.format_exc_info,
            renderer,
        ],
        wrapper_class=structlog.make_filtering_bound_logger(logging.getLevelName(level.upper())),
        cache_logger_on_first_use=True,
    )


def bind_request(request_id: str, tenant_id: str | None = None, trace_id: str | None = None) -> None:
    structlog.contextvars.clear_contextvars()
    structlog.contextvars.bind_contextvars(request_id=request_id, tenant_id=tenant_id, trace_id=trace_id or request_id)
