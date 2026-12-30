"""Eval artifact store: dataset versions + labels, run history, config snapshots."""

from __future__ import annotations

from typing import Any, Protocol, runtime_checkable

from genai_platform.domain.models.evals import ConfigSnapshot, EvalDatasetLabel, EvalDatasetVersion, EvalRun


@runtime_checkable
class EvalStorePort(Protocol):
    async def put_dataset(
        self, name: str, rows: list[dict[str, Any]], *, kind: str, notes: str, actor: str
    ) -> EvalDatasetVersion:
        """Append a version; idempotent when the content equals the latest version."""
        ...

    async def dataset_rows(self, name: str, version: int) -> list[dict[str, Any]] | None: ...

    async def dataset_versions(self, name: str) -> list[EvalDatasetVersion]: ...

    async def dataset_names(self) -> list[str]: ...

    async def set_dataset_label(self, name: str, label: str, version: int, *, actor: str) -> EvalDatasetLabel: ...

    async def dataset_labels(self, name: str) -> list[EvalDatasetLabel]: ...

    async def save_snapshot(self, snapshot: ConfigSnapshot) -> ConfigSnapshot: ...

    async def get_snapshot(self, snapshot_id: str) -> ConfigSnapshot | None: ...

    async def list_snapshots(self, *, environment: str | None = None, limit: int = 50) -> list[ConfigSnapshot]: ...

    async def record_run(self, run: EvalRun) -> None: ...

    async def get_run(self, run_id: str) -> EvalRun | None: ...

    async def list_runs(
        self, *, label: str | None = None, passed: bool | None = None, limit: int = 50
    ) -> list[EvalRun]:
        """Newest first."""
        ...
