"""Enforce hexagonal dependency rules by statically scanning imports (AST, no execution)."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

PKG = Path(__file__).resolve().parents[2] / "src" / "genai_platform"

FORBIDDEN_EVERYWHERE_INNER = (
    "fastapi",
    "starlette",
    "uvicorn",
    "redis",
    "sqlalchemy",
    "asyncpg",
    "httpx",
    "openai",
    "anthropic",
    "google",
    "cohere",
    "boto3",
    "aioboto3",
    "qdrant_client",
    "neo4j",
    "opentelemetry",
    "langfuse",
    "langsmith",
    "deepeval",
    "structlog",
    "yaml",
    "pydantic_settings",
    "sentence_transformers",
)
RULES = {
    "domain": (
        "genai_platform.application",
        "genai_platform.adapters",
        "genai_platform.bootstrap",
        "genai_platform.obs",
        "genai_platform.testing",
        *FORBIDDEN_EVERYWHERE_INNER,
    ),
    "application": (
        "genai_platform.adapters",
        "genai_platform.bootstrap",
        "genai_platform.obs",
        "genai_platform.testing",
        *FORBIDDEN_EVERYWHERE_INNER,
    ),
}


def imports_of(path: Path) -> set[str]:
    tree = ast.parse(path.read_text())
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names.update(a.name for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            names.add(node.module)
    return names


@pytest.mark.parametrize("layer", sorted(RULES))
def test_layer_has_no_outward_imports(layer: str) -> None:
    violations = []
    for path in (PKG / layer).rglob("*.py"):
        for name in imports_of(path):
            for banned in RULES[layer]:
                if name == banned or name.startswith(banned + "."):
                    violations.append(f"{path.relative_to(PKG)} imports {name}")
    assert not violations, "\n".join(violations)


def test_application_imports_only_domain_or_itself() -> None:
    bad = []
    for path in (PKG / "application").rglob("*.py"):
        for name in imports_of(path):
            if name.startswith("genai_platform.") and not name.startswith(
                ("genai_platform.domain", "genai_platform.application")
            ):
                bad.append(f"{path.relative_to(PKG)} -> {name}")
    assert not bad, bad


def test_testing_package_has_no_vendor_imports() -> None:
    for path in (PKG / "testing").rglob("*.py"):
        for name in imports_of(path):
            assert not name.startswith(("genai_platform.adapters", "genai_platform.bootstrap", "redis", "fastapi"))
