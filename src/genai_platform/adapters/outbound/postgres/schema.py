"""Ordered Postgres migrations: the single source of truth for the schema.

Alembic revisions (``postgres/migrations/versions``) execute these statements, and
``apply_schema`` runs the same list for throwaway test schemas, so tests and production can
never drift. ``%(dims)s`` is the embedding dimension (``postgres.embedding_dimensions``).
Add a migration by appending here and creating the matching Alembic revision file.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Migration:
    revision: str
    upgrade: str
    downgrade: str


BASELINE = """
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS usage_reservations (
    reservation_id  TEXT PRIMARY KEY,
    tenant_id       TEXT NOT NULL,
    limiter_key     TEXT NOT NULL,
    reserved_tokens INTEGER NOT NULL,
    status          TEXT NOT NULL DEFAULT 'pending',
    settled_tokens  INTEGER,
    job_id          TEXT,
    created_at      TIMESTAMPTZ NOT NULL,
    expires_at      TIMESTAMPTZ NOT NULL
);
CREATE INDEX IF NOT EXISTS usage_reservations_pending_idx
    ON usage_reservations (expires_at) WHERE status = 'pending';

CREATE TABLE IF NOT EXISTS usage_ledger (
    entry_id        TEXT PRIMARY KEY,
    reservation_id  TEXT NOT NULL UNIQUE REFERENCES usage_reservations(reservation_id),
    tenant_id       TEXT NOT NULL,
    provider        TEXT NOT NULL,
    model           TEXT NOT NULL,
    input_tokens    INTEGER NOT NULL,
    output_tokens   INTEGER NOT NULL,
    cost_usd        NUMERIC(18, 8) NOT NULL,
    fencing_token   BIGINT,
    partial         BOOLEAN NOT NULL DEFAULT FALSE,
    created_at      TIMESTAMPTZ NOT NULL
);
CREATE INDEX IF NOT EXISTS usage_ledger_tenant_idx ON usage_ledger (tenant_id, created_at);

CREATE TABLE IF NOT EXISTS job_fences (job_id TEXT PRIMARY KEY, high_water BIGINT NOT NULL);

CREATE TABLE IF NOT EXISTS reconciliation_drift (
    id BIGSERIAL PRIMARY KEY, tenant_id TEXT NOT NULL, period TEXT NOT NULL,
    ledger_usd NUMERIC(18, 8) NOT NULL, provider_usd NUMERIC(18, 8) NOT NULL,
    drift_usd NUMERIC(18, 8) NOT NULL, flagged BOOLEAN NOT NULL, created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS outbox (
    event_id TEXT PRIMARY KEY, topic TEXT NOT NULL, payload JSONB NOT NULL,
    created_at TIMESTAMPTZ NOT NULL, published_at TIMESTAMPTZ
);
CREATE INDEX IF NOT EXISTS outbox_unpublished_idx ON outbox (created_at) WHERE published_at IS NULL;

CREATE TABLE IF NOT EXISTS chunks (
    chunk_id TEXT PRIMARY KEY, tenant_id TEXT NOT NULL, document_id TEXT NOT NULL, ordinal INTEGER NOT NULL,
    text TEXT NOT NULL, acl TEXT[] NOT NULL DEFAULT '{}', source TEXT, metadata JSONB NOT NULL DEFAULT '{}',
    embedding vector(%(dims)s), tsv tsvector GENERATED ALWAYS AS (to_tsvector('english', text)) STORED
);
CREATE INDEX IF NOT EXISTS chunks_tenant_doc_idx ON chunks (tenant_id, document_id);
CREATE INDEX IF NOT EXISTS chunks_embedding_idx ON chunks USING hnsw (embedding vector_cosine_ops);
CREATE INDEX IF NOT EXISTS chunks_tsv_idx ON chunks USING gin (tsv);

CREATE TABLE IF NOT EXISTS episodes (
    episode_id TEXT PRIMARY KEY, tenant_id TEXT NOT NULL, subject TEXT NOT NULL, summary TEXT NOT NULL,
    created_at TIMESTAMPTZ NOT NULL,
    tsv tsvector GENERATED ALWAYS AS (to_tsvector('english', subject || ' ' || summary)) STORED
);
CREATE INDEX IF NOT EXISTS episodes_tsv_idx ON episodes USING gin (tsv);
"""

BASELINE_DOWN = """
DROP TABLE IF EXISTS episodes, chunks, outbox, reconciliation_drift, job_fences, usage_ledger, usage_reservations;
"""

PLATFORM = """
CREATE TABLE IF NOT EXISTS documents (
    tenant_id TEXT NOT NULL, document_id TEXT NOT NULL, version INTEGER NOT NULL, content_hash TEXT NOT NULL,
    index_profile TEXT NOT NULL, chunk_count INTEGER NOT NULL DEFAULT 0, acl TEXT[] NOT NULL DEFAULT '{}',
    source TEXT, owner_id TEXT, title TEXT, status TEXT NOT NULL, sensitivity TEXT[] NOT NULL DEFAULT '{}',
    legal_hold BOOLEAN NOT NULL DEFAULT FALSE, text TEXT NOT NULL DEFAULT '', metadata JSONB NOT NULL DEFAULT '{}',
    created_at TIMESTAMPTZ NOT NULL, updated_at TIMESTAMPTZ NOT NULL, expires_at TIMESTAMPTZ,
    PRIMARY KEY (tenant_id, document_id)
);
CREATE INDEX IF NOT EXISTS documents_profile_idx ON documents (index_profile) WHERE status = 'active';
CREATE INDEX IF NOT EXISTS documents_owner_idx ON documents (tenant_id, owner_id);
CREATE INDEX IF NOT EXISTS documents_expiry_idx ON documents (expires_at) WHERE expires_at IS NOT NULL;
CREATE INDEX IF NOT EXISTS documents_updated_idx ON documents (tenant_id, updated_at);

CREATE TABLE IF NOT EXISTS index_generations (tenant_id TEXT PRIMARY KEY, generation BIGINT NOT NULL);

CREATE TABLE IF NOT EXISTS prompt_versions (
    scope TEXT NOT NULL, name TEXT NOT NULL, version INTEGER NOT NULL, template TEXT NOT NULL,
    variables TEXT[] NOT NULL DEFAULT '{}', description TEXT NOT NULL DEFAULT '', model_tier TEXT,
    temperature DOUBLE PRECISION, max_output_tokens INTEGER, content_hash TEXT NOT NULL,
    changelog TEXT NOT NULL DEFAULT '', created_by TEXT NOT NULL, created_at TIMESTAMPTZ NOT NULL,
    PRIMARY KEY (scope, name, version)
);
CREATE TABLE IF NOT EXISTS prompt_labels (
    scope TEXT NOT NULL, name TEXT NOT NULL, label TEXT NOT NULL, version INTEGER NOT NULL,
    updated_by TEXT NOT NULL, updated_at TIMESTAMPTZ NOT NULL, PRIMARY KEY (scope, name, label),
    FOREIGN KEY (scope, name, version) REFERENCES prompt_versions (scope, name, version)
);

CREATE TABLE IF NOT EXISTS response_records (
    tenant_id TEXT NOT NULL, response_id TEXT NOT NULL, user_id TEXT NOT NULL, kind TEXT NOT NULL,
    model TEXT NOT NULL DEFAULT '', prompt_refs TEXT[] NOT NULL DEFAULT '{}', metadata JSONB NOT NULL DEFAULT '{}',
    created_at TIMESTAMPTZ NOT NULL, PRIMARY KEY (tenant_id, response_id)
);
CREATE INDEX IF NOT EXISTS response_records_user_idx ON response_records (tenant_id, user_id);
CREATE INDEX IF NOT EXISTS response_records_created_idx ON response_records (created_at);

CREATE TABLE IF NOT EXISTS feedback (
    feedback_id TEXT PRIMARY KEY, tenant_id TEXT NOT NULL, user_id TEXT NOT NULL, response_id TEXT NOT NULL,
    body JSONB NOT NULL, negative BOOLEAN NOT NULL, created_at TIMESTAMPTZ NOT NULL
);
CREATE INDEX IF NOT EXISTS feedback_tenant_idx ON feedback (tenant_id, created_at);
CREATE INDEX IF NOT EXISTS feedback_user_idx ON feedback (tenant_id, user_id);

CREATE TABLE IF NOT EXISTS approvals (
    tenant_id TEXT NOT NULL, approval_id TEXT NOT NULL, run_id TEXT NOT NULL, requested_by TEXT NOT NULL,
    status TEXT NOT NULL, body JSONB NOT NULL, created_at TIMESTAMPTZ NOT NULL, expires_at TIMESTAMPTZ NOT NULL,
    PRIMARY KEY (tenant_id, approval_id)
);
CREATE INDEX IF NOT EXISTS approvals_pending_idx ON approvals (tenant_id, created_at) WHERE status = 'pending';
CREATE INDEX IF NOT EXISTS approvals_expiry_idx ON approvals (expires_at) WHERE status = 'pending';

CREATE TABLE IF NOT EXISTS audit_log (
    id BIGSERIAL PRIMARY KEY, tenant_id TEXT NOT NULL, event TEXT NOT NULL, actor TEXT NOT NULL DEFAULT '',
    data JSONB NOT NULL, created_at TIMESTAMPTZ NOT NULL, prev_hash TEXT NOT NULL, hash TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS audit_log_tenant_idx ON audit_log (tenant_id, id);
CREATE INDEX IF NOT EXISTS audit_log_actor_idx ON audit_log (tenant_id, actor);
-- Append-only: application role gets INSERT/SELECT only; retention runs as the owner role.
REVOKE UPDATE ON audit_log FROM PUBLIC;

CREATE TABLE IF NOT EXISTS eval_dataset_versions (
    name TEXT NOT NULL, version INTEGER NOT NULL, content_hash TEXT NOT NULL, row_count INTEGER NOT NULL,
    kind TEXT NOT NULL, notes TEXT NOT NULL DEFAULT '', created_by TEXT NOT NULL, created_at TIMESTAMPTZ NOT NULL,
    rows JSONB NOT NULL, PRIMARY KEY (name, version)
);
CREATE TABLE IF NOT EXISTS eval_dataset_labels (
    name TEXT NOT NULL, label TEXT NOT NULL, version INTEGER NOT NULL, updated_by TEXT NOT NULL,
    updated_at TIMESTAMPTZ NOT NULL, PRIMARY KEY (name, label)
);
CREATE TABLE IF NOT EXISTS config_snapshots (
    snapshot_id TEXT PRIMARY KEY, environment TEXT NOT NULL, content JSONB NOT NULL, created_at TIMESTAMPTZ NOT NULL,
    created_by TEXT NOT NULL, note TEXT NOT NULL DEFAULT '', git_sha TEXT
);
CREATE TABLE IF NOT EXISTS eval_runs (
    run_id TEXT PRIMARY KEY, created_at TIMESTAMPTZ NOT NULL, environment TEXT NOT NULL, label TEXT NOT NULL,
    passed BOOLEAN NOT NULL, body JSONB NOT NULL
);
CREATE INDEX IF NOT EXISTS eval_runs_label_idx ON eval_runs (label, created_at DESC);
"""

PLATFORM_DOWN = """
DROP TABLE IF EXISTS eval_runs, config_snapshots, eval_dataset_labels, eval_dataset_versions, audit_log, approvals,
    feedback, response_records, prompt_labels, prompt_versions, index_generations, documents;
"""

MEMORY = """
CREATE TABLE IF NOT EXISTS memories (
    tenant_id TEXT NOT NULL, memory_id TEXT NOT NULL, namespace TEXT NOT NULL, kind TEXT NOT NULL,
    key TEXT, content TEXT NOT NULL, tags TEXT[] NOT NULL DEFAULT '{}',
    importance DOUBLE PRECISION NOT NULL, confidence DOUBLE PRECISION NOT NULL, source TEXT NOT NULL,
    origin TEXT, embedding vector(%(dims)s), pinned BOOLEAN NOT NULL DEFAULT FALSE,
    sensitivity TEXT[] NOT NULL DEFAULT '{}', created_at TIMESTAMPTZ NOT NULL, updated_at TIMESTAMPTZ NOT NULL,
    last_accessed_at TIMESTAMPTZ, access_count INTEGER NOT NULL DEFAULT 0, expires_at TIMESTAMPTZ,
    supersedes TEXT, metadata JSONB NOT NULL DEFAULT '{}',
    tsv tsvector GENERATED ALWAYS AS (to_tsvector('english', coalesce(key, '') || ' ' || content)) STORED,
    PRIMARY KEY (tenant_id, memory_id)
);
CREATE INDEX IF NOT EXISTS memories_ns_idx ON memories (tenant_id, namespace, kind);
CREATE INDEX IF NOT EXISTS memories_key_idx ON memories (tenant_id, namespace, kind, key) WHERE key IS NOT NULL;
CREATE INDEX IF NOT EXISTS memories_expiry_idx ON memories (expires_at) WHERE expires_at IS NOT NULL;
CREATE INDEX IF NOT EXISTS memories_tsv_idx ON memories USING gin (tsv);
CREATE INDEX IF NOT EXISTS memories_embedding_idx ON memories USING hnsw (embedding vector_cosine_ops);
"""

MEMORY_DOWN = """
DROP TABLE IF EXISTS memories;
"""

MIGRATIONS: tuple[Migration, ...] = (
    Migration("0001_baseline", BASELINE, BASELINE_DOWN),
    Migration("0002_platform", PLATFORM, PLATFORM_DOWN),
    Migration("0003_memory", MEMORY, MEMORY_DOWN),
)
