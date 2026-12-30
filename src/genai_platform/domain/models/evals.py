"""Versioned eval datasets, recorded eval runs and configuration snapshots."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime
from typing import Any

from pydantic import BaseModel, ConfigDict, Field


def rows_hash(rows: list[dict[str, Any]]) -> str:
    material = "\n".join(json.dumps(r, sort_keys=True, separators=(",", ":"), default=str) for r in rows)
    return hashlib.sha256(material.encode()).hexdigest()


class EvalDatasetVersion(BaseModel):
    model_config = ConfigDict(frozen=True)

    name: str
    version: int
    content_hash: str
    row_count: int
    kind: str = "generic"  # rag | corpus | agent_trajectory | adversarial | generic
    notes: str = ""
    created_by: str = "system"
    created_at: datetime


class EvalDatasetLabel(BaseModel):
    model_config = ConfigDict(frozen=True)

    name: str
    label: str
    version: int
    updated_by: str = "system"
    updated_at: datetime


class ConfigSnapshot(BaseModel):
    """Effective configuration (secrets removed) at a point in time; id = content hash."""

    model_config = ConfigDict(frozen=True)

    snapshot_id: str
    environment: str
    content: dict[str, Any]
    created_at: datetime
    created_by: str = "system"
    note: str = ""
    git_sha: str | None = None

    @staticmethod
    def id_for(environment: str, content: dict[str, Any]) -> str:
        raw = environment + json.dumps(content, sort_keys=True, default=str)
        return hashlib.sha256(raw.encode()).hexdigest()[:16]


class EvalRun(BaseModel):
    model_config = ConfigDict(frozen=True)

    run_id: str
    created_at: datetime
    environment: str
    label: str = "adhoc"  # ci | nightly | release | adhoc ...
    suites: tuple[str, ...]
    passed: bool
    metrics: dict[str, dict[str, float]]  # suite -> metric -> value
    checks: list[dict[str, Any]] = Field(default_factory=list)
    dataset_versions: dict[str, int] = Field(default_factory=dict)
    prompt_refs: tuple[str, ...] = ()
    config_snapshot_id: str | None = None
    git_sha: str | None = None
    report: dict[str, Any] = Field(default_factory=dict)  # per-suite case results
