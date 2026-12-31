"""Server-side FastAPI client shared by the Streamlit workspace and CLI examples."""

from __future__ import annotations

import json
import os
from collections.abc import Iterator
from typing import Any
from urllib.parse import urlsplit

import httpx


class PlatformError(Exception):
    """A message safe to show without request data or provider response bodies."""


class PlatformClient:
    def __init__(self) -> None:
        self.base_url = os.environ.get("GENAI_API_URL", "http://127.0.0.1:8000").rstrip("/")
        self.tenant_id = os.environ.get("GENAI_EXAMPLE_TENANT", "default")
        self.user_id = os.environ.get("GENAI_EXAMPLE_USER", "example-user")
        self.groups = os.environ.get("GENAI_EXAMPLE_GROUPS", "eng")
        self.token = os.environ.get("GENAI_EXAMPLE_BEARER_TOKEN")
        url = urlsplit(self.base_url)
        local = url.hostname in {"localhost", "127.0.0.1", "::1"}
        if url.scheme not in {"http", "https"} or not url.hostname or url.username or url.query or url.fragment:
            raise PlatformError("Invalid API URL.")
        if not local and (url.scheme != "https" or not self.token):
            raise PlatformError("Remote APIs require HTTPS and GENAI_EXAMPLE_BEARER_TOKEN.")
        self.timeout = httpx.Timeout(135, connect=5)

    def headers(self) -> dict[str, str]:
        if self.token:
            return {"Authorization": f"Bearer {self.token}"}
        return {"X-Tenant-ID": self.tenant_id, "X-User-ID": self.user_id, "X-Groups": self.groups}

    def request(self, method: str, path: str, **kwargs: Any) -> Any:
        try:
            response = httpx.request(
                method, self.base_url + path, headers=self.headers(), timeout=self.timeout, **kwargs
            )
            response.raise_for_status()
            return response.json()
        except (httpx.HTTPError, ValueError) as exc:
            raise _failure(exc) from exc

    def post(self, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        return self.request("POST", path, json=payload)

    def upload(self, name: str, data: bytes) -> dict[str, Any]:
        return self.request("POST", "/v1/documents", files={"file": (name, data)})

    def stream(self, messages: list[dict[str, str]], metadata: dict[str, Any]) -> Iterator[str]:
        """Consume the platform's one-line JSON SSE events. Only done commits a turn."""
        try:
            with httpx.stream(
                "POST",
                self.base_url + "/v1/chat/stream",
                headers=self.headers(),
                timeout=self.timeout,
                json={"messages": messages},
            ) as response:
                response.raise_for_status()
                event = ""
                for line in response.iter_lines():
                    if line.startswith("event:"):
                        event = line[6:].strip()
                    elif line.startswith("data:"):
                        data = json.loads(line[5:])
                        if event == "delta":
                            yield data["text"]
                        elif event == "usage":
                            metadata["usage"] = data
                        elif event == "done":
                            metadata.update(data, response_id=response.headers["X-Response-Id"])
                            return
                        elif event == "error":
                            raise PlatformError("Generation stopped. Check input policy and API logs.")
                raise PlatformError("Stream interrupted. The partial turn was discarded.")
        except (httpx.HTTPError, ValueError, KeyError, TypeError) as exc:
            raise _failure(exc) from exc


def _failure(exc: Exception) -> PlatformError:
    if isinstance(exc, httpx.HTTPStatusError):
        response = exc.response
        hint = {
            401: "Check credentials",
            403: "Check permissions",
            413: "Reduce input size",
            422: "Check input and policy",
            429: "Quota reached",
        }.get(response.status_code, "Check API logs")
        return PlatformError(
            f"{hint} (HTTP {response.status_code}, request {response.headers.get('x-request-id', 'unknown')})."
        )
    return PlatformError("API unavailable or invalid response. Check GENAI_API_URL and /readyz.")


def print_json(value: Any) -> None:
    print(json.dumps(value, indent=2, ensure_ascii=False))
