"""YAML deep-merge, env overrides, cross-field validation, registry validation."""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from genai_platform.bootstrap import registry
from genai_platform.bootstrap.settings import deep_merge, load_settings
from tests.conftest import CONFIG_DIR


def test_deep_merge_semantics() -> None:
    base = {"a": {"b": 1, "c": [1, 2]}, "x": 1}
    assert deep_merge(base, {"a": {"c": [3]}, "y": 2}) == {"a": {"b": 1, "c": [3]}, "x": 1, "y": 2}
    assert base["a"]["c"] == [1, 2]  # input not mutated


@pytest.mark.parametrize("env", ["local", "staging", "prod"])
def test_all_environments_valid(env: str) -> None:
    s = load_settings(CONFIG_DIR, env=env)
    assert registry.validate(s) == []
    assert s.app.environment == env
    assert {"default", "acme"} <= set(s.tenants)


def test_environment_overlay_and_env_var_precedence(monkeypatch: pytest.MonkeyPatch) -> None:
    assert load_settings(CONFIG_DIR, env="staging").adapters.lease == "redis"
    monkeypatch.setenv("GENAI__ADAPTERS__LEASE", "memory")
    monkeypatch.setenv("GENAI__AGENT__MAX_STEPS", "3")
    s = load_settings(CONFIG_DIR, env="staging")
    assert s.adapters.lease == "memory" and s.agent.max_steps == 3


def test_heartbeat_must_tolerate_a_missed_beat() -> None:
    with pytest.raises(ValidationError, match="heartbeat"):
        load_settings(CONFIG_DIR, overrides={"leases": {"ttl_seconds": 10, "heartbeat_seconds": 8}})


def test_unknown_tier_references_rejected() -> None:
    with pytest.raises(ValidationError, match="unknown tiers"):
        load_settings(CONFIG_DIR, overrides={"models": {"fallbacks": {"premium": ["nope"]}}})


def test_registry_rejects_unknown_adapter() -> None:
    s = load_settings(CONFIG_DIR, overrides={"adapters": {"vector": "faiss"}})
    assert any("faiss" in e for e in registry.validate(s))


def test_missing_environment_file(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_settings(CONFIG_DIR, env="does-not-exist")


async def test_unconfigured_prod_refuses_startup():
    from genai_platform.bootstrap.container import build_container
    from genai_platform.domain.errors import ConfigurationError

    with pytest.raises(ConfigurationError, match="real providers"):
        await build_container(load_settings(env="prod"))
