"""In-memory eval store (tests)."""

from __future__ import annotations

import copy
from typing import Any

from genai_platform.domain.models.evals import ConfigSnapshot, EvalDatasetLabel, EvalDatasetVersion, EvalRun, rows_hash
from genai_platform.domain.ports.clock import Clock, SystemClock


class InMemoryEvalStore:
    def __init__(self, *, clock: Clock | None = None) -> None:
        self._clock = clock or SystemClock()
        self._versions: dict[str, list[tuple[EvalDatasetVersion, list[dict[str, Any]]]]] = {}
        self._labels: dict[tuple[str, str], EvalDatasetLabel] = {}
        self._snapshots: dict[str, ConfigSnapshot] = {}
        self._runs: list[EvalRun] = []

    async def put_dataset(
        self, name: str, rows: list[dict[str, Any]], *, kind: str, notes: str, actor: str
    ) -> EvalDatasetVersion:
        versions = self._versions.setdefault(name, [])
        h = rows_hash(rows)
        if versions and versions[-1][0].content_hash == h:
            return versions[-1][0]
        v = EvalDatasetVersion(
            name=name,
            version=len(versions) + 1,
            content_hash=h,
            row_count=len(rows),
            kind=kind,
            notes=notes,
            created_by=actor,
            created_at=self._clock.now(),
        )
        versions.append((v, copy.deepcopy(rows)))
        return v

    async def dataset_rows(self, name: str, version: int) -> list[dict[str, Any]] | None:
        versions = self._versions.get(name, [])
        return copy.deepcopy(versions[version - 1][1]) if 0 < version <= len(versions) else None

    async def dataset_versions(self, name: str) -> list[EvalDatasetVersion]:
        return [v for v, _ in self._versions.get(name, [])]

    async def dataset_names(self) -> list[str]:
        return sorted(self._versions)

    async def set_dataset_label(self, name: str, label: str, version: int, *, actor: str) -> EvalDatasetLabel:
        lab = EvalDatasetLabel(name=name, label=label, version=version, updated_by=actor, updated_at=self._clock.now())
        self._labels[(name, label)] = lab
        return lab

    async def dataset_labels(self, name: str) -> list[EvalDatasetLabel]:
        return sorted((v for (n, _), v in self._labels.items() if n == name), key=lambda x: x.label)

    async def save_snapshot(self, snapshot: ConfigSnapshot) -> ConfigSnapshot:
        return self._snapshots.setdefault(snapshot.snapshot_id, snapshot)

    async def get_snapshot(self, snapshot_id: str) -> ConfigSnapshot | None:
        return self._snapshots.get(snapshot_id)

    async def list_snapshots(self, *, environment: str | None = None, limit: int = 50) -> list[ConfigSnapshot]:
        rows = [s for s in self._snapshots.values() if environment is None or s.environment == environment]
        return sorted(rows, key=lambda s: s.created_at, reverse=True)[:limit]

    async def record_run(self, run: EvalRun) -> None:
        self._runs.append(run)

    async def get_run(self, run_id: str) -> EvalRun | None:
        return next((r for r in self._runs if r.run_id == run_id), None)

    async def list_runs(
        self, *, label: str | None = None, passed: bool | None = None, limit: int = 50
    ) -> list[EvalRun]:
        rows = [r for r in self._runs if (label is None or r.label == label) and (passed is None or r.passed == passed)]
        return sorted(rows, key=lambda r: r.created_at, reverse=True)[:limit]
