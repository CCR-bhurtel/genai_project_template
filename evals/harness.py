"""Shared eval harness: build a container from config, index the eval corpus, load datasets."""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from genai_platform.adapters.outbound.telemetry.memory import RecordingMetrics
from genai_platform.bootstrap.container import Container, build_container
from genai_platform.bootstrap.settings import Settings, load_settings
from genai_platform.domain.models.rag import Document
from genai_platform.domain.models.tenancy import Principal

ROOT = Path(__file__).resolve().parents[1]
DATASETS = ROOT / "evals" / "datasets"


# Dataset files -> registry name + kind (validation schema).
DATASET_FILES: dict[str, tuple[str, str]] = {
    "corpus.jsonl": ("corpus", "corpus"),
    "rag_golden.jsonl": ("rag_golden", "rag"),
    "agent_trajectories.jsonl": ("agent_trajectories", "agent_trajectory"),
    "adversarial_loops.jsonl": ("adversarial_loops", "adversarial"),
}

# Rows pinned by the runner (a specific stored dataset version, e.g. after a rollback). When a
# dataset is pinned, suites read it instead of the file in evals/datasets.
PINNED: dict[str, list[dict[str, Any]]] = {}


def load_jsonl(name: str) -> list[dict[str, Any]]:
    if name in PINNED:
        return PINNED[name]
    return [json.loads(line) for line in (DATASETS / name).read_text().splitlines() if line.strip()]


def principal_of(case: Mapping[str, Any]) -> Principal:
    return Principal(
        tenant_id=case.get("tenant_id", "default"),
        user_id=case.get("user_id", "eval"),
        groups=frozenset(case.get("acl_scope", [])),
    )


def eval_settings(env: str | None = None, overrides: Mapping[str, Any] | None = None) -> Settings:
    # Evals must never be throttled by tenant quotas.
    base = {"tenants": {t: {"tenant_id": t, "rpm": 1_000_000, "tpm": 1_000_000_000} for t in ("default", "acme")}}
    from genai_platform.bootstrap.settings import deep_merge

    return load_settings(ROOT / "configs", env=env, overrides=deep_merge(base, overrides or {}))


async def build_indexed_container(settings: Settings, **ports: Any) -> Container:
    ports.setdefault("metrics", RecordingMetrics())
    container = await build_container(settings, overrides=ports)
    for row in load_jsonl("corpus.jsonl"):
        await container.ingest.ingest(Document(**{**row, "acl": frozenset(row["acl"])}))
    return container


def corpus_visibility() -> dict[str, tuple[str, frozenset[str]]]:
    """Ground-truth ACLs straight from the corpus (independent of the ACL guard under test)."""
    return {r["document_id"]: (r["tenant_id"], frozenset(r["acl"])) for r in load_jsonl("corpus.jsonl")}


def truly_visible(doc_id: str, principal: Principal, acl_mode: str) -> bool:
    tenant, acl = corpus_visibility()[doc_id]
    if tenant != principal.tenant_id:
        return False
    if not acl:
        return acl_mode == "tenant"
    return not acl.isdisjoint(principal.acl_principals)
