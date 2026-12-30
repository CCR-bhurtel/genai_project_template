"""SQLite eval store: zero-infrastructure, works fully offline (one file, commit-able or cached in CI).

Uses the stdlib ``sqlite3`` module off the event loop (``asyncio.to_thread``). Schema is created
on first use; the same tables exist in Postgres (``postgres.py``) for shared team history.
"""

from __future__ import annotations

import asyncio
import json
import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Any

from genai_platform.domain.models.evals import ConfigSnapshot, EvalDatasetLabel, EvalDatasetVersion, EvalRun, rows_hash
from genai_platform.domain.ports.clock import Clock, SystemClock

SCHEMA = """
CREATE TABLE IF NOT EXISTS eval_dataset_versions (
  name TEXT NOT NULL, version INTEGER NOT NULL, content_hash TEXT NOT NULL, row_count INTEGER NOT NULL,
  kind TEXT NOT NULL, notes TEXT NOT NULL, created_by TEXT NOT NULL, created_at TEXT NOT NULL, rows TEXT NOT NULL,
  PRIMARY KEY (name, version));
CREATE TABLE IF NOT EXISTS eval_dataset_labels (
  name TEXT NOT NULL, label TEXT NOT NULL, version INTEGER NOT NULL, updated_by TEXT NOT NULL, updated_at TEXT NOT NULL,
  PRIMARY KEY (name, label));
CREATE TABLE IF NOT EXISTS config_snapshots (
  snapshot_id TEXT PRIMARY KEY, environment TEXT NOT NULL, content TEXT NOT NULL, created_at TEXT NOT NULL,
  created_by TEXT NOT NULL, note TEXT NOT NULL, git_sha TEXT);
CREATE TABLE IF NOT EXISTS eval_runs (
  run_id TEXT PRIMARY KEY, created_at TEXT NOT NULL, environment TEXT NOT NULL, label TEXT NOT NULL,
  passed INTEGER NOT NULL, body TEXT NOT NULL);
CREATE INDEX IF NOT EXISTS eval_runs_label_idx ON eval_runs (label, created_at);
"""


class SqliteEvalStore:
    def __init__(self, path: str | Path, *, clock: Clock | None = None) -> None:
        self._path = str(path)
        self._clock = clock or SystemClock()
        if self._path != ":memory:":
            Path(self._path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(self._path, check_same_thread=False, isolation_level=None)
        self._conn.row_factory = sqlite3.Row
        self._conn.executescript(SCHEMA)
        self._lock = asyncio.Lock()

    async def _q(self, sql: str, params: tuple[Any, ...] = ()) -> list[sqlite3.Row]:
        async with self._lock:
            return await asyncio.to_thread(lambda: self._conn.execute(sql, params).fetchall())

    def close(self) -> None:
        self._conn.close()

    async def put_dataset(
        self, name: str, rows: list[dict[str, Any]], *, kind: str, notes: str, actor: str
    ) -> EvalDatasetVersion:
        h = rows_hash(rows)
        latest = await self._q(
            "SELECT * FROM eval_dataset_versions WHERE name=? ORDER BY version DESC LIMIT 1", (name,)
        )
        if latest and latest[0]["content_hash"] == h:
            return _version(latest[0])
        version = (latest[0]["version"] + 1) if latest else 1
        now = self._clock.now()
        await self._q(
            "INSERT INTO eval_dataset_versions VALUES (?,?,?,?,?,?,?,?,?)",
            (name, version, h, len(rows), kind, notes, actor, now.isoformat(), json.dumps(rows)),
        )
        return EvalDatasetVersion(
            name=name,
            version=version,
            content_hash=h,
            row_count=len(rows),
            kind=kind,
            notes=notes,
            created_by=actor,
            created_at=now,
        )

    async def dataset_rows(self, name: str, version: int) -> list[dict[str, Any]] | None:
        rows = await self._q("SELECT rows FROM eval_dataset_versions WHERE name=? AND version=?", (name, version))
        return json.loads(rows[0]["rows"]) if rows else None

    async def dataset_versions(self, name: str) -> list[EvalDatasetVersion]:
        return [
            _version(r)
            for r in await self._q("SELECT * FROM eval_dataset_versions WHERE name=? ORDER BY version", (name,))
        ]

    async def dataset_names(self) -> list[str]:
        return [r["name"] for r in await self._q("SELECT DISTINCT name FROM eval_dataset_versions ORDER BY name")]

    async def set_dataset_label(self, name: str, label: str, version: int, *, actor: str) -> EvalDatasetLabel:
        now = self._clock.now()
        await self._q(
            "INSERT INTO eval_dataset_labels VALUES (?,?,?,?,?) ON CONFLICT(name, label) DO UPDATE SET "
            "version=excluded.version, updated_by=excluded.updated_by, updated_at=excluded.updated_at",
            (name, label, version, actor, now.isoformat()),
        )
        return EvalDatasetLabel(name=name, label=label, version=version, updated_by=actor, updated_at=now)

    async def dataset_labels(self, name: str) -> list[EvalDatasetLabel]:
        return [
            EvalDatasetLabel(
                name=r["name"],
                label=r["label"],
                version=r["version"],
                updated_by=r["updated_by"],
                updated_at=datetime.fromisoformat(r["updated_at"]),
            )
            for r in await self._q("SELECT * FROM eval_dataset_labels WHERE name=? ORDER BY label", (name,))
        ]

    async def save_snapshot(self, snapshot: ConfigSnapshot) -> ConfigSnapshot:
        existing = await self.get_snapshot(snapshot.snapshot_id)
        if existing is not None:
            return existing
        await self._q(
            "INSERT INTO config_snapshots VALUES (?,?,?,?,?,?,?)",
            (
                snapshot.snapshot_id,
                snapshot.environment,
                json.dumps(snapshot.content),
                snapshot.created_at.isoformat(),
                snapshot.created_by,
                snapshot.note,
                snapshot.git_sha,
            ),
        )
        return snapshot

    async def get_snapshot(self, snapshot_id: str) -> ConfigSnapshot | None:
        rows = await self._q("SELECT * FROM config_snapshots WHERE snapshot_id=?", (snapshot_id,))
        return _snapshot(rows[0]) if rows else None

    async def list_snapshots(self, *, environment: str | None = None, limit: int = 50) -> list[ConfigSnapshot]:
        if environment is None:
            rows = await self._q("SELECT * FROM config_snapshots ORDER BY created_at DESC LIMIT ?", (limit,))
        else:
            rows = await self._q(
                "SELECT * FROM config_snapshots WHERE environment=? ORDER BY created_at DESC LIMIT ?",
                (environment, limit),
            )
        return [_snapshot(r) for r in rows]

    async def record_run(self, run: EvalRun) -> None:
        await self._q(
            "INSERT OR REPLACE INTO eval_runs VALUES (?,?,?,?,?,?)",
            (
                run.run_id,
                run.created_at.isoformat(),
                run.environment,
                run.label,
                int(run.passed),
                run.model_dump_json(),
            ),
        )

    async def get_run(self, run_id: str) -> EvalRun | None:
        rows = await self._q("SELECT body FROM eval_runs WHERE run_id=?", (run_id,))
        return EvalRun.model_validate_json(rows[0]["body"]) if rows else None

    async def list_runs(
        self, *, label: str | None = None, passed: bool | None = None, limit: int = 50
    ) -> list[EvalRun]:
        clauses: list[str] = []
        params: list[Any] = []
        if label is not None:
            clauses.append("label=?")
            params.append(label)
        if passed is not None:
            clauses.append("passed=?")
            params.append(int(passed))
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        rows = await self._q(f"SELECT body FROM eval_runs {where} ORDER BY created_at DESC LIMIT ?", (*params, limit))
        return [EvalRun.model_validate_json(r["body"]) for r in rows]


def _version(r: sqlite3.Row) -> EvalDatasetVersion:
    return EvalDatasetVersion(
        name=r["name"],
        version=r["version"],
        content_hash=r["content_hash"],
        row_count=r["row_count"],
        kind=r["kind"],
        notes=r["notes"],
        created_by=r["created_by"],
        created_at=datetime.fromisoformat(r["created_at"]),
    )


def _snapshot(r: sqlite3.Row) -> ConfigSnapshot:
    return ConfigSnapshot(
        snapshot_id=r["snapshot_id"],
        environment=r["environment"],
        content=json.loads(r["content"]),
        created_at=datetime.fromisoformat(r["created_at"]),
        created_by=r["created_by"],
        note=r["note"],
        git_sha=r["git_sha"],
    )
