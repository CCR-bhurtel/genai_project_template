"""Small local API client shared by the runnable example projects."""

from __future__ import annotations

import os
from typing import Any

import httpx


class PlatformClient:
    """HTTP client for a running platform API.

    Defaults are deliberately suitable only for the local header-auth development setup.
    Configure a real bearer token and production auth rather than forwarding these headers
    outside localhost.
    """

    def __init__(self) -> None:
        self.base_url = os.environ.get("GENAI_API_URL", "http://127.0.0.1:8000").rstrip("/")
        self.tenant_id = os.environ.get("GENAI_EXAMPLE_TENANT", "default")
        self.user_id = os.environ.get("GENAI_EXAMPLE_USER", "example-user")
        self.groups = os.environ.get("GENAI_EXAMPLE_GROUPS", "eng")
        self.token = os.environ.get("GENAI_EXAMPLE_BEARER_TOKEN")

    def headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self.token:
            headers["Authorization"] = f"Bearer {self.token}"
        else:
            headers.update(
                {
                    "X-Tenant-ID": self.tenant_id,
                    "X-User-ID": self.user_id,
                    "X-Groups": self.groups,
                }
            )
        return headers

    def post(self, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        response = httpx.post(
            f"{self.base_url}{path}",
            headers=self.headers(),
            json=payload,
            timeout=httpx.Timeout(90.0, connect=5.0),
        )
        response.raise_for_status()
        return response.json()


def print_json(value: Any) -> None:
    import json

    print(json.dumps(value, indent=2, ensure_ascii=False))
