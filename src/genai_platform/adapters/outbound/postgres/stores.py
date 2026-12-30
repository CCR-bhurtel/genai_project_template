"""Postgres implementations of the platform stores (asyncpg pool; schema in ``schema.py``).

Every class only needs a pool, so any of them can be swapped for another backend through
``configs`` (``adapters.documents: memory|postgres`` ...) without touching application code.
"""

from __future__ import annotations

import json
from datetime import datetime
from typing import Any

from genai_platform.adapters.outbound._postgres import PgPool
from genai_platform.adapters.outbound.telemetry._chain import GENESIS, chain_hash, verify_rows
from genai_platform.domain.models.documents import DocumentQuery, DocumentRecord, DocumentStatus
from genai_platform.domain.models.evals import ConfigSnapshot, EvalDatasetLabel, EvalDatasetVersion, EvalRun, rows_hash
from genai_platform.domain.models.feedback import Feedback, ResponseKind, ResponseRecord
from genai_platform.domain.models.prompts import PromptDraft, PromptLabel, PromptTemplate
from genai_platform.domain.models.tools import ApprovalRequest, ApprovalStatus
from genai_platform.domain.ports.clock import Clock, SystemClock


def _n(status: str) -> int:
    """asyncpg command status ``"DELETE 3"`` -> 3."""
    try:
        return int(status.split()[-1])
    except (ValueError, IndexError):
        return 0


def _json(v: Any) -> Any:
    return json.loads(v) if isinstance(v, str) else v


# --- documents ------------------------------------------------------------------------------------


class PostgresDocumentRegistry:
    def __init__(self, pool: PgPool) -> None:
        self._pool = pool

    @staticmethod
    def _rec(r: Any) -> DocumentRecord:
        return DocumentRecord(
            tenant_id=r["tenant_id"],
            document_id=r["document_id"],
            version=r["version"],
            content_hash=r["content_hash"],
            index_profile=r["index_profile"],
            chunk_count=r["chunk_count"],
            acl=frozenset(r["acl"] or ()),
            source=r["source"],
            owner_id=r["owner_id"],
            title=r["title"],
            status=DocumentStatus(r["status"]),
            sensitivity=tuple(r["sensitivity"] or ()),
            legal_hold=r["legal_hold"],
            text=r["text"],
            metadata=_json(r["metadata"]) or {},
            created_at=r["created_at"],
            updated_at=r["updated_at"],
            expires_at=r["expires_at"],
        )

    async def get(self, tenant_id: str, document_id: str) -> DocumentRecord | None:
        async with self._pool.acquire() as c:
            r = await c.fetchrow(
                "SELECT * FROM documents WHERE tenant_id=$1 AND document_id=$2", tenant_id, document_id
            )
        return self._rec(r) if r else None

    async def _bump(self, conn: Any, tenant_id: str) -> int:
        return int(
            await conn.fetchval(
                """INSERT INTO index_generations (tenant_id, generation) VALUES ($1, 1)
                   ON CONFLICT (tenant_id) DO UPDATE SET generation = index_generations.generation + 1
                   RETURNING generation""",
                tenant_id,
            )
        )

    async def save(self, record: DocumentRecord) -> int:
        r = record
        async with self._pool.acquire() as c, c.transaction():
            await c.execute(
                """INSERT INTO documents (tenant_id, document_id, version, content_hash, index_profile, chunk_count, acl,
                     source, owner_id, title, status, sensitivity, legal_hold, text, metadata, created_at, updated_at,
                     expires_at)
                   VALUES ($1,$2,$3,$4,$5,$6,$7,$8,$9,$10,$11,$12,$13,$14,$15::jsonb,$16,$17,$18)
                   ON CONFLICT (tenant_id, document_id) DO UPDATE SET version=EXCLUDED.version,
                     content_hash=EXCLUDED.content_hash, index_profile=EXCLUDED.index_profile,
                     chunk_count=EXCLUDED.chunk_count, acl=EXCLUDED.acl, source=EXCLUDED.source,
                     owner_id=EXCLUDED.owner_id, title=EXCLUDED.title, status=EXCLUDED.status,
                     sensitivity=EXCLUDED.sensitivity, legal_hold=EXCLUDED.legal_hold, text=EXCLUDED.text,
                     metadata=EXCLUDED.metadata, updated_at=EXCLUDED.updated_at, expires_at=EXCLUDED.expires_at""",
                r.tenant_id,
                r.document_id,
                r.version,
                r.content_hash,
                r.index_profile,
                r.chunk_count,
                sorted(r.acl),
                r.source,
                r.owner_id,
                r.title,
                r.status.value,
                list(r.sensitivity),
                r.legal_hold,
                r.text,
                json.dumps(r.metadata),
                r.created_at,
                r.updated_at,
                r.expires_at,
            )
            return await self._bump(c, r.tenant_id)

    async def mark_deleted(self, tenant_id: str, document_id: str, *, at: datetime) -> int | None:
        async with self._pool.acquire() as c, c.transaction():
            status = await c.execute(
                """UPDATE documents SET status='deleted', text='', chunk_count=0, updated_at=$3
                   WHERE tenant_id=$1 AND document_id=$2""",
                tenant_id,
                document_id,
                at,
            )
            if not _n(status):
                return None
            return await self._bump(c, tenant_id)

    async def purge(self, tenant_id: str, document_id: str) -> bool:
        async with self._pool.acquire() as c:
            return (
                _n(
                    await c.execute(
                        "DELETE FROM documents WHERE tenant_id=$1 AND document_id=$2", tenant_id, document_id
                    )
                )
                > 0
            )

    async def find(self, query: DocumentQuery) -> list[DocumentRecord]:
        clauses, params = [], []

        def add(sql: str, value: Any) -> None:
            params.append(value)
            clauses.append(sql.replace("?", f"${len(params)}"))

        if query.tenant_id is not None:
            add("tenant_id = ?", query.tenant_id)
        if query.owner_id is not None:
            add("owner_id = ?", query.owner_id)
        if query.status is not None:
            add("status = ?", query.status.value)
        if query.profile_not is not None:
            add("index_profile <> ?", query.profile_not)
        if query.expires_before is not None:
            add("expires_at <= ?", query.expires_before)
        if query.updated_before is not None:
            add("updated_at <= ?", query.updated_before)
        where = ("WHERE " + " AND ".join(clauses)) if clauses else ""
        params += [query.limit, query.offset]
        sql = f"SELECT * FROM documents {where} ORDER BY tenant_id, document_id LIMIT ${len(params) - 1} OFFSET ${len(params)}"
        async with self._pool.acquire() as c:
            rows = await c.fetch(sql, *params)
        return [self._rec(r) for r in rows]

    async def generation(self, tenant_id: str) -> int:
        async with self._pool.acquire() as c:
            v = await c.fetchval("SELECT generation FROM index_generations WHERE tenant_id=$1", tenant_id)
        return int(v or 0)

    async def tenants(self) -> list[str]:
        async with self._pool.acquire() as c:
            return [r["tenant_id"] for r in await c.fetch("SELECT DISTINCT tenant_id FROM documents ORDER BY 1")]


# --- prompts ------------------------------------------------------------------------------------


class PostgresPromptStore:
    def __init__(self, pool: PgPool, *, clock: Clock | None = None) -> None:
        self._pool = pool
        self._clock = clock or SystemClock()

    @staticmethod
    def _tpl(r: Any) -> PromptTemplate:
        return PromptTemplate(
            name=r["name"],
            version=r["version"],
            template=r["template"],
            variables=tuple(r["variables"] or ()),
            description=r["description"],
            tenant_id=r["scope"] or None,
            model_tier=r["model_tier"],
            temperature=r["temperature"],
            max_output_tokens=r["max_output_tokens"],
            content_hash=r["content_hash"],
            changelog=r["changelog"],
            created_by=r["created_by"],
            created_at=r["created_at"],
        )

    async def create_version(self, draft: PromptDraft, *, variables: tuple[str, ...]) -> PromptTemplate:
        scope = draft.tenant_id or ""
        async with self._pool.acquire() as c, c.transaction():
            await c.execute("SELECT pg_advisory_xact_lock(hashtext($1))", f"prompt:{scope}:{draft.name}")
            latest = await c.fetchrow(
                "SELECT * FROM prompt_versions WHERE scope=$1 AND name=$2 ORDER BY version DESC LIMIT 1",
                scope,
                draft.name,
            )
            if latest is not None and latest["content_hash"] == draft.content_hash:
                return self._tpl(latest)
            version = (latest["version"] + 1) if latest else 1
            row = await c.fetchrow(
                """INSERT INTO prompt_versions (scope, name, version, template, variables, description, model_tier,
                     temperature, max_output_tokens, content_hash, changelog, created_by, created_at)
                   VALUES ($1,$2,$3,$4,$5,$6,$7,$8,$9,$10,$11,$12,$13) RETURNING *""",
                scope,
                draft.name,
                version,
                draft.template,
                list(variables),
                draft.description,
                draft.model_tier,
                draft.temperature,
                draft.max_output_tokens,
                draft.content_hash,
                draft.changelog,
                draft.created_by,
                self._clock.now(),
            )
        return self._tpl(row)

    async def get(self, name: str, version: int, *, tenant_id: str | None = None) -> PromptTemplate | None:
        async with self._pool.acquire() as c:
            r = await c.fetchrow(
                "SELECT * FROM prompt_versions WHERE scope=$1 AND name=$2 AND version=$3",
                tenant_id or "",
                name,
                version,
            )
        return self._tpl(r) if r else None

    async def versions(self, name: str, *, tenant_id: str | None = None) -> list[PromptTemplate]:
        async with self._pool.acquire() as c:
            rows = await c.fetch(
                "SELECT * FROM prompt_versions WHERE scope=$1 AND name=$2 ORDER BY version", tenant_id or "", name
            )
        return [self._tpl(r) for r in rows]

    async def set_label(
        self, name: str, label: str, version: int, *, tenant_id: str | None = None, actor: str = "system"
    ) -> PromptLabel:
        now = self._clock.now()
        async with self._pool.acquire() as c:
            await c.execute(
                """INSERT INTO prompt_labels (scope, name, label, version, updated_by, updated_at)
                   VALUES ($1,$2,$3,$4,$5,$6) ON CONFLICT (scope, name, label)
                   DO UPDATE SET version=EXCLUDED.version, updated_by=EXCLUDED.updated_by, updated_at=EXCLUDED.updated_at""",
                tenant_id or "",
                name,
                label,
                version,
                actor,
                now,
            )
        return PromptLabel(
            name=name, label=label, version=version, tenant_id=tenant_id, updated_by=actor, updated_at=now
        )

    async def labels(self, name: str, *, tenant_id: str | None = None) -> list[PromptLabel]:
        async with self._pool.acquire() as c:
            rows = await c.fetch(
                "SELECT * FROM prompt_labels WHERE scope=$1 AND name=$2 ORDER BY label", tenant_id or "", name
            )
        return [
            PromptLabel(
                name=r["name"],
                label=r["label"],
                version=r["version"],
                tenant_id=r["scope"] or None,
                updated_by=r["updated_by"],
                updated_at=r["updated_at"],
            )
            for r in rows
        ]

    async def names(self, *, tenant_id: str | None = None) -> list[str]:
        async with self._pool.acquire() as c:
            rows = await c.fetch(
                "SELECT DISTINCT name FROM prompt_versions WHERE scope=$1 ORDER BY name", tenant_id or ""
            )
        return [r["name"] for r in rows]


# --- feedback -----------------------------------------------------------------------------------


class PostgresFeedbackStore:
    def __init__(self, pool: PgPool) -> None:
        self._pool = pool

    async def record_response(self, record: ResponseRecord) -> None:
        async with self._pool.acquire() as c:
            await c.execute(
                """INSERT INTO response_records (tenant_id, response_id, user_id, kind, model, prompt_refs, metadata,
                     created_at) VALUES ($1,$2,$3,$4,$5,$6,$7::jsonb,$8) ON CONFLICT DO NOTHING""",
                record.tenant_id,
                record.response_id,
                record.user_id,
                record.kind.value,
                record.model,
                list(record.prompt_refs),
                json.dumps(record.metadata),
                record.created_at,
            )

    async def get_response(self, tenant_id: str, response_id: str) -> ResponseRecord | None:
        async with self._pool.acquire() as c:
            r = await c.fetchrow(
                "SELECT * FROM response_records WHERE tenant_id=$1 AND response_id=$2", tenant_id, response_id
            )
        if r is None:
            return None
        return ResponseRecord(
            response_id=r["response_id"],
            tenant_id=r["tenant_id"],
            user_id=r["user_id"],
            kind=ResponseKind(r["kind"]),
            model=r["model"],
            prompt_refs=tuple(r["prompt_refs"] or ()),
            created_at=r["created_at"],
            metadata=_json(r["metadata"]) or {},
        )

    async def submit(self, feedback: Feedback) -> None:
        async with self._pool.acquire() as c:
            await c.execute(
                """INSERT INTO feedback (feedback_id, tenant_id, user_id, response_id, body, negative, created_at)
                   VALUES ($1,$2,$3,$4,$5::jsonb,$6,$7)""",
                feedback.feedback_id,
                feedback.tenant_id,
                feedback.user_id,
                feedback.response_id,
                feedback.model_dump_json(),
                feedback.negative,
                feedback.created_at,
            )

    async def list(
        self, tenant_id: str, *, since: datetime | None = None, user_id: str | None = None, limit: int = 500
    ) -> list[Feedback]:
        async with self._pool.acquire() as c:
            rows = await c.fetch(
                """SELECT body FROM feedback WHERE tenant_id=$1 AND ($2::timestamptz IS NULL OR created_at >= $2)
                   AND ($3::text IS NULL OR user_id=$3) ORDER BY created_at DESC LIMIT $4""",
                tenant_id,
                since,
                user_id,
                limit,
            )
        return [Feedback.model_validate(_json(r["body"])) for r in rows]

    async def delete_user(self, tenant_id: str, user_id: str) -> int:
        async with self._pool.acquire() as c, c.transaction():
            a = _n(await c.execute("DELETE FROM feedback WHERE tenant_id=$1 AND user_id=$2", tenant_id, user_id))
            b = _n(
                await c.execute("DELETE FROM response_records WHERE tenant_id=$1 AND user_id=$2", tenant_id, user_id)
            )
        return a + b

    async def purge_before(self, cutoff: datetime, *, tenant_id: str | None = None) -> dict[str, int]:
        async with self._pool.acquire() as c, c.transaction():
            f = _n(
                await c.execute(
                    "DELETE FROM feedback WHERE created_at < $1 AND ($2::text IS NULL OR tenant_id=$2)",
                    cutoff,
                    tenant_id,
                )
            )
            r = _n(
                await c.execute(
                    "DELETE FROM response_records WHERE created_at < $1 AND ($2::text IS NULL OR tenant_id=$2)",
                    cutoff,
                    tenant_id,
                )
            )
        return {"feedback": f, "responses": r}


# --- approvals ----------------------------------------------------------------------------------


class PostgresApprovalStore:
    def __init__(self, pool: PgPool) -> None:
        self._pool = pool

    async def create(self, request: ApprovalRequest) -> ApprovalRequest:
        async with self._pool.acquire() as c:
            await c.execute(
                """INSERT INTO approvals (tenant_id, approval_id, run_id, requested_by, status, body, created_at,
                     expires_at) VALUES ($1,$2,$3,$4,$5,$6::jsonb,$7,$8) ON CONFLICT DO NOTHING""",
                request.tenant_id,
                request.approval_id,
                request.run_id,
                request.requested_by,
                request.status.value,
                request.model_dump_json(),
                request.created_at,
                request.expires_at,
            )
        stored = await self.get(request.tenant_id, request.approval_id)
        assert stored is not None
        return stored

    async def get(self, tenant_id: str, approval_id: str) -> ApprovalRequest | None:
        async with self._pool.acquire() as c:
            r = await c.fetchrow(
                "SELECT body FROM approvals WHERE tenant_id=$1 AND approval_id=$2", tenant_id, approval_id
            )
        return ApprovalRequest.model_validate(_json(r["body"])) if r else None

    async def decide(
        self, tenant_id: str, approval_id: str, *, status: ApprovalStatus, actor: str, reason: str, at: datetime
    ) -> ApprovalRequest | None:
        async with self._pool.acquire() as c, c.transaction():
            r = await c.fetchrow(
                "SELECT body FROM approvals WHERE tenant_id=$1 AND approval_id=$2 AND status='pending' FOR UPDATE",
                tenant_id,
                approval_id,
            )
            if r is None:
                return None
            cur = ApprovalRequest.model_validate(_json(r["body"]))
            new = cur.model_copy(update={"status": status, "decided_by": actor, "decided_at": at, "reason": reason})
            await c.execute(
                "UPDATE approvals SET status=$3, body=$4::jsonb WHERE tenant_id=$1 AND approval_id=$2",
                tenant_id,
                approval_id,
                status.value,
                new.model_dump_json(),
            )
        return new

    async def list(
        self, tenant_id: str, *, status: ApprovalStatus | None = ApprovalStatus.PENDING, limit: int = 100
    ) -> list[ApprovalRequest]:
        async with self._pool.acquire() as c:
            rows = await c.fetch(
                """SELECT body FROM approvals WHERE tenant_id=$1 AND ($2::text IS NULL OR status=$2)
                   ORDER BY created_at LIMIT $3""",
                tenant_id,
                status.value if status else None,
                limit,
            )
        return [ApprovalRequest.model_validate(_json(r["body"])) for r in rows]

    async def expire(self, now: datetime) -> int:
        async with self._pool.acquire() as c:
            return _n(
                await c.execute(
                    """UPDATE approvals SET status='expired',
                     body = jsonb_set(jsonb_set(body, '{status}', '"expired"'), '{decided_at}', to_jsonb($1::timestamptz))
                   WHERE status='pending' AND expires_at <= $1""",
                    now,
                )
            )

    async def delete_user(self, tenant_id: str, user_id: str) -> int:
        async with self._pool.acquire() as c:
            return _n(
                await c.execute("DELETE FROM approvals WHERE tenant_id=$1 AND requested_by=$2", tenant_id, user_id)
            )

    async def purge_before(self, cutoff: datetime, *, tenant_id: str | None = None) -> int:
        async with self._pool.acquire() as c:
            return _n(
                await c.execute(
                    """DELETE FROM approvals WHERE created_at < $1 AND status <> 'pending'
                   AND ($2::text IS NULL OR tenant_id=$2)""",
                    cutoff,
                    tenant_id,
                )
            )


# --- audit --------------------------------------------------------------------------------------


class PostgresAuditStore:
    """Append-only, hash-chained audit log. Inserts for one tenant are serialized with an advisory
    transaction lock so the chain has no forks under concurrency."""

    def __init__(self, pool: PgPool, *, clock: Clock | None = None) -> None:
        self._pool = pool
        self._clock = clock or SystemClock()

    async def write(self, event: str, *, tenant_id: str, data: Any) -> None:
        payload = json.loads(json.dumps(dict(data), default=str))
        at = self._clock.now()
        actor = str(payload.get("actor") or payload.get("user_id") or "")
        async with self._pool.acquire() as c, c.transaction():
            await c.execute("SELECT pg_advisory_xact_lock(hashtext($1))", f"audit:{tenant_id}")
            prev = (
                await c.fetchval("SELECT hash FROM audit_log WHERE tenant_id=$1 ORDER BY id DESC LIMIT 1", tenant_id)
                or GENESIS
            )
            await c.execute(
                """INSERT INTO audit_log (tenant_id, event, actor, data, created_at, prev_hash, hash)
                   VALUES ($1,$2,$3,$4::jsonb,$5,$6,$7)""",
                tenant_id,
                event,
                actor,
                json.dumps(payload),
                at,
                prev,
                chain_hash(prev, tenant_id, event, payload, at),
            )

    async def query(
        self, tenant_id: str, *, since: datetime | None = None, actor: str | None = None, limit: int = 500
    ) -> list[dict[str, Any]]:
        async with self._pool.acquire() as c:
            rows = await c.fetch(
                """SELECT tenant_id, event, actor, data, created_at, prev_hash, hash FROM audit_log
                   WHERE tenant_id=$1 AND ($2::timestamptz IS NULL OR created_at >= $2) AND ($3::text IS NULL OR actor=$3)
                   ORDER BY id DESC LIMIT $4""",
                tenant_id,
                since,
                actor,
                limit,
            )
        return [{**dict(r), "data": _json(r["data"])} for r in reversed(rows)]

    async def verify_chain(self, tenant_id: str) -> bool:
        async with self._pool.acquire() as c:
            rows = await c.fetch(
                "SELECT tenant_id, event, data, created_at, prev_hash, hash FROM audit_log WHERE tenant_id=$1 ORDER BY id",
                tenant_id,
            )
        return verify_rows([{**dict(r), "data": _json(r["data"])} for r in rows])

    async def purge_before(self, cutoff: datetime, *, tenant_id: str | None = None) -> int:
        async with self._pool.acquire() as c:
            return _n(
                await c.execute(
                    "DELETE FROM audit_log WHERE created_at < $1 AND ($2::text IS NULL OR tenant_id=$2)",
                    cutoff,
                    tenant_id,
                )
            )


# --- evals --------------------------------------------------------------------------------------


class PostgresEvalStore:
    def __init__(self, pool: PgPool, *, clock: Clock | None = None) -> None:
        self._pool = pool
        self._clock = clock or SystemClock()

    @staticmethod
    def _ver(r: Any) -> EvalDatasetVersion:
        return EvalDatasetVersion(
            name=r["name"],
            version=r["version"],
            content_hash=r["content_hash"],
            row_count=r["row_count"],
            kind=r["kind"],
            notes=r["notes"],
            created_by=r["created_by"],
            created_at=r["created_at"],
        )

    async def put_dataset(
        self, name: str, rows: list[dict[str, Any]], *, kind: str, notes: str, actor: str
    ) -> EvalDatasetVersion:
        h = rows_hash(rows)
        async with self._pool.acquire() as c, c.transaction():
            await c.execute("SELECT pg_advisory_xact_lock(hashtext($1))", f"evalds:{name}")
            latest = await c.fetchrow(
                "SELECT * FROM eval_dataset_versions WHERE name=$1 ORDER BY version DESC LIMIT 1", name
            )
            if latest is not None and latest["content_hash"] == h:
                return self._ver(latest)
            row = await c.fetchrow(
                """INSERT INTO eval_dataset_versions (name, version, content_hash, row_count, kind, notes, created_by,
                     created_at, rows) VALUES ($1,$2,$3,$4,$5,$6,$7,$8,$9::jsonb) RETURNING *""",
                name,
                (latest["version"] + 1) if latest else 1,
                h,
                len(rows),
                kind,
                notes,
                actor,
                self._clock.now(),
                json.dumps(rows),
            )
        return self._ver(row)

    async def dataset_rows(self, name: str, version: int) -> list[dict[str, Any]] | None:
        async with self._pool.acquire() as c:
            v = await c.fetchval("SELECT rows FROM eval_dataset_versions WHERE name=$1 AND version=$2", name, version)
        return _json(v) if v is not None else None

    async def dataset_versions(self, name: str) -> list[EvalDatasetVersion]:
        async with self._pool.acquire() as c:
            rows = await c.fetch("SELECT * FROM eval_dataset_versions WHERE name=$1 ORDER BY version", name)
        return [self._ver(r) for r in rows]

    async def dataset_names(self) -> list[str]:
        async with self._pool.acquire() as c:
            return [r["name"] for r in await c.fetch("SELECT DISTINCT name FROM eval_dataset_versions ORDER BY 1")]

    async def set_dataset_label(self, name: str, label: str, version: int, *, actor: str) -> EvalDatasetLabel:
        now = self._clock.now()
        async with self._pool.acquire() as c:
            await c.execute(
                """INSERT INTO eval_dataset_labels VALUES ($1,$2,$3,$4,$5) ON CONFLICT (name, label)
                   DO UPDATE SET version=EXCLUDED.version, updated_by=EXCLUDED.updated_by, updated_at=EXCLUDED.updated_at""",
                name,
                label,
                version,
                actor,
                now,
            )
        return EvalDatasetLabel(name=name, label=label, version=version, updated_by=actor, updated_at=now)

    async def dataset_labels(self, name: str) -> list[EvalDatasetLabel]:
        async with self._pool.acquire() as c:
            rows = await c.fetch("SELECT * FROM eval_dataset_labels WHERE name=$1 ORDER BY label", name)
        return [EvalDatasetLabel(**dict(r)) for r in rows]

    async def save_snapshot(self, snapshot: ConfigSnapshot) -> ConfigSnapshot:
        async with self._pool.acquire() as c:
            await c.execute(
                """INSERT INTO config_snapshots VALUES ($1,$2,$3::jsonb,$4,$5,$6,$7) ON CONFLICT DO NOTHING""",
                snapshot.snapshot_id,
                snapshot.environment,
                json.dumps(snapshot.content),
                snapshot.created_at,
                snapshot.created_by,
                snapshot.note,
                snapshot.git_sha,
            )
        stored = await self.get_snapshot(snapshot.snapshot_id)
        assert stored is not None
        return stored

    async def get_snapshot(self, snapshot_id: str) -> ConfigSnapshot | None:
        async with self._pool.acquire() as c:
            r = await c.fetchrow("SELECT * FROM config_snapshots WHERE snapshot_id=$1", snapshot_id)
        return ConfigSnapshot(**{**dict(r), "content": _json(r["content"])}) if r else None

    async def list_snapshots(self, *, environment: str | None = None, limit: int = 50) -> list[ConfigSnapshot]:
        async with self._pool.acquire() as c:
            rows = await c.fetch(
                """SELECT * FROM config_snapshots WHERE ($1::text IS NULL OR environment=$1)
                   ORDER BY created_at DESC LIMIT $2""",
                environment,
                limit,
            )
        return [ConfigSnapshot(**{**dict(r), "content": _json(r["content"])}) for r in rows]

    async def record_run(self, run: EvalRun) -> None:
        async with self._pool.acquire() as c:
            await c.execute(
                """INSERT INTO eval_runs VALUES ($1,$2,$3,$4,$5,$6::jsonb)
                   ON CONFLICT (run_id) DO UPDATE SET body=EXCLUDED.body, passed=EXCLUDED.passed""",
                run.run_id,
                run.created_at,
                run.environment,
                run.label,
                run.passed,
                run.model_dump_json(),
            )

    async def get_run(self, run_id: str) -> EvalRun | None:
        async with self._pool.acquire() as c:
            v = await c.fetchval("SELECT body FROM eval_runs WHERE run_id=$1", run_id)
        return EvalRun.model_validate(_json(v)) if v is not None else None

    async def list_runs(
        self, *, label: str | None = None, passed: bool | None = None, limit: int = 50
    ) -> list[EvalRun]:
        async with self._pool.acquire() as c:
            rows = await c.fetch(
                """SELECT body FROM eval_runs WHERE ($1::text IS NULL OR label=$1) AND ($2::bool IS NULL OR passed=$2)
                   ORDER BY created_at DESC LIMIT $3""",
                label,
                passed,
                limit,
            )
        return [EvalRun.model_validate(_json(r["body"])) for r in rows]
