# Repository map and reading order

The repository is a layered Python service with configuration, background processes, evaluation tooling, deployment assets, and documentation alongside the application package. Read the root entry points first, then trace one feature vertically; do not treat the alphabetical file listing as a dependency graph.

## Recommended reading sequence

### 1. Establish purpose and commands

- [Project README](../../README.md): capabilities, quick start, commands, and links to operational docs.
- [pyproject.toml](../../pyproject.toml): Python version, runtime dependencies, optional extras, scripts, pytest/Ruff/MyPy configuration, and package build setup.
- [Makefile](../../Makefile): the commands the maintainers expect to run locally and in CI.
- [docker-compose.yml](../../docker-compose.yml): local Postgres/pgvector and Redis services; it does not start the API.

### 2. Understand the runtime configuration

Read [base.yaml](../../configs/base.yaml) first, then [models.yaml](../../configs/models.yaml), [rag.yaml](../../configs/rag.yaml), [evals.yaml](../../configs/evals.yaml), [guardrails.yaml](../../configs/guardrails.yaml), [prompts.yaml](../../configs/prompts.yaml), [tools.yaml](../../configs/tools.yaml), [memory.yaml](../../configs/memory.yaml), tenant YAML files, and finally the relevant environment overlay. This follows the merge order documented in the settings loader.

- [configs/](../../configs/) is the editable configuration surface. `base.yaml` supplies defaults; the feature files configure capability-specific behavior; `tenants/` configures tenant policy; `environments/` overlays runtime differences.
- [local.yaml](../../configs/environments/local.yaml) is a small local overlay, not a fully isolated configuration. It does not replace all base values.
- [staging.yaml](../../configs/environments/staging.yaml) and [prod.yaml](../../configs/environments/prod.yaml) contain deployment examples that must be made specific to the target organization.
- [`.env.example`](../../.env.example) lists environment variables, but is not loaded by the application. See `load_raw_config()` and `load_settings()` in [settings.py](../../src/genai_platform/bootstrap/settings.py) for actual precedence and loading behavior.

### 3. Learn the dependency direction

The intended inward direction is:

```text
HTTP / CLI / worker entry points
            ↓
application services and use cases
            ↓
domain models, policies, and ports

bootstrap composes application services with adapter implementations
outbound adapters implement ports and contact external systems
```

The `domain` and `application` layers should not reach outward to FastAPI, database clients, vendor SDKs, or bootstrap. [test_architecture.py](../../tests/unit/test_architecture.py) enforces the principal import boundaries with an AST scan.

### 4. Read the composition root and one vertical slice

- [settings.py](../../src/genai_platform/bootstrap/settings.py): typed settings, validation, YAML merge order, environment overrides, and config-directory selection.
- [registry.py](../../src/genai_platform/bootstrap/registry.py): configured adapter/provider names mapped to lazy factories.
- [container.py](../../src/genai_platform/bootstrap/container.py): builds ports and wires them into application services. It is the composition root and deliberately knows both application and adapters.
- [app.py](../../src/genai_platform/adapters/inbound/http/fastapi/app.py): HTTP app factory, middleware, error mapping, routers, lifespan, and metrics route.
- Then trace a route such as [chat.py](../../src/genai_platform/adapters/inbound/http/fastapi/routes/chat.py) into [chat_stream.py](../../src/genai_platform/application/use_cases/chat_stream.py), the domain ports it calls, and a configured outbound adapter.

## Root-level files

| Path | Purpose / why to read it |
|---|---|
| [README.md](../../README.md) | Product overview and local operating instructions. |
| [pyproject.toml](../../pyproject.toml) | Dependencies, extras, scripts, package/test/lint/type configuration. |
| [uv.lock](../../uv.lock) | Locked dependency resolution for uv; regenerate deliberately when dependency declarations change. |
| [Makefile](../../Makefile) | Common developer, test, eval, Docker, migration, and deployment validation targets. |
| [Dockerfile](../../Dockerfile) | Multi-stage API/worker images, runtime user, entrypoints, and build extras. |
| [docker-compose.yml](../../docker-compose.yml) | Local Postgres/pgvector and Redis containers and volumes. |
| [alembic.ini](../../alembic.ini) | Alembic configuration; migrations themselves live under the Postgres adapter. |
| [.env.example](../../.env.example) | Names of optional environment variables; values are placeholders. Not auto-loaded. |
| [.gitignore](../../.gitignore), [.dockerignore](../../.dockerignore) | Local/generated artifacts excluded from version control or image build context. |
| [.github/workflows/](../../.github/workflows/) | CI, deployment orchestration, and security scanning. Start at `ci.yml`, then `deploy.yml` and `_rollout.yml`; `security.yml` is the separate security workflow. |

## `src/genai_platform`: production package

### `domain/`: vocabulary and boundaries

Read this layer when you need to understand *what* the system promises without learning a vendor or transport implementation.

- `domain/errors.py`: typed domain/application errors used for error handling across layers.
- `domain/models/`: typed records and values, including budgets, compliance, documents, evals, feedback, leases, memory, messages, prompts, RAG, security, tenancy, and tools. These schemas are shared by workflows and adapters.
- `domain/policies/`: deterministic domain rules such as context budgeting, JSON schema handling, agent loop policy, Markdown normalization, pricing, model routing, and prompt templating.
- `domain/ports/`: Protocol interfaces for approvals, cache, clock, documents, eval storage, feedback, guardrails, identity, lease, ledger, LLM/embeddings/reranking, memory, prompts, queues, quota, telemetry, and vector search. When adding a capability, decide its contract here before implementing an adapter.

### `application/`: use cases and orchestration

This layer uses domain models/ports, but should not know FastAPI, Redis clients, SQLAlchemy, or model-provider SDKs.

- `use_cases/`: `chat_stream.py`, `rag_answer.py`, `retrieval.py`, `ingest_pipeline.py`, `agent_supervisor.py`, and `builtin_tools.py` implement major user journeys. Read these first for feature behavior.
- `guards/`: ACL, cost/budget, deadlines, and runaway-loop controls.
- `resilience/`: bulkhead, circuit breaker, model gateway, and retry policy.
- `security/`: detectors, guardrail orchestration, and spotlighting.
- `context/`: compaction and context packing/token budgeting.
- `ingestion/`: chunking and Markdown processing helpers used by ingestion.
- `memory/`: memory configuration, extraction, forgetting, recall/association, tools, working memory, and manager composition.
- `tools/`: tool registry, built-ins, execution gate, approvals, and approval workflow.
- `prompts/`, `evals/`, `reconciliation/`: prompt lifecycle, application eval registry, billing/lease/usage reconciliation.
- Top-level services such as `compliance.py`, `feedback.py`, `tenancy.py`, `agents_catalog.py`, `_aio.py`: governance, feedback, tenant policy access, agent catalog, and shared async helpers.
- `jobs/leased_runner.py`: leased job execution behavior shared with workers.

### `adapters/inbound/`: ways into the application

- `http/fastapi/app.py`: app construction, middleware registration, error translation, route inclusion, and metrics endpoint.
- `http/fastapi/dependencies.py`: container lookup, principal authentication, role checks, and drain-state access.
- `http/fastapi/middleware.py`: HTTP hardening, body limits, and metrics middleware.
- `http/fastapi/sse.py`: server-sent event response mechanics.
- `http/fastapi/routes/`: endpoint groups: `admin`, `agents`, `approvals`, `chat`, `documents`, `evals`, `feedback`, `health`, `ingest`, `memory`, `privacy`, and `rag`. Start with a route, not every route at once.
- `cli/main.py`: operator command parser and dispatch for config, migrations, ingestion/reindex, prompts, retention, privacy, dead letters, and reaping.

### `adapters/outbound/`: implementations and external systems

Treat these as implementations of `domain/ports/`; select them through configuration and the registry rather than constructing them from a use case.

- Shared resources/helpers: `_postgres.py`, `_redis.py`, and `_text.py` contain client/pool or text utilities shared by adapters.
- `llm/`: fake and provider LLMs (Anthropic, Bedrock, Gemini, OpenAI-compatible, vLLM) plus provider error translation.
- `embeddings/`: deterministic hashing/fake, OpenAI, Cohere, and local BGE embedders.
- `rerankers/`: no-op/fake, Cohere, and cross-encoder rankers.
- `vector/`: in-memory vector search, BM25 lexical search, hybrid reciprocal-rank fusion, pgvector, and Qdrant.
- `postgres/`: relational stores/schema/migrator and Alembic environment/revisions. `schema.py` and migrations must be evolved together and reviewed for safe rollout order.
- `queue/`: memory/Redis/SQS queues, dead-letter storage, Postgres outbox, and queue Lua scripts.
- `leases/`: in-memory and Redis lease implementations, heartbeat renewal, and Lua scripts for lease/fencing operations.
- `ratelimit/`: memory and Redis quota implementations, with Redis Lua scripts for reserve/refund/settle behavior.
- `cache/`: in-memory and Redis exact/semantic caches.
- `memory/`: in-memory and Redis short-term memory, Postgres episodic/LTM storage, and Neo4j graph memory.
- Capability stores: `approvals/`, `documents/`, `evals/`, `feedback/`, `ledger/`, and `prompts/` contain memory or persistent stores for those port families.
- `identity/`: trusted-header and JWT/OIDC identity adapters.
- `parsers/`: basic HTML/Markdown/plain parsing, optional PDF parsing, and optional Docling parsing.
- `security/`: optional external security/moderation integration.
- `telemetry/`: no-op, recording, OpenTelemetry, Prometheus, Langfuse, LangSmith, fan-out, and chain helpers.

Optional adapters often import SDKs lazily. Check the matching optional extra in `pyproject.toml` and the factory in `bootstrap/registry.py` before enabling one.

### `bootstrap/`, `obs/`, and `testing/`

- `bootstrap/settings.py`: configuration and validation.
- `bootstrap/registry.py`: adapter factory table and selection validation.
- `bootstrap/container.py`: composition root and service/port assembly.
- `bootstrap/lifespan.py`: API startup, readiness, drain, signal handling, and shutdown lifecycle.
- `bootstrap/migrate.py`: migration command bridge.
- `bootstrap/ai_security.py`: guardrail/detector construction from settings.
- `obs/`: logging and metric setup/helpers used at runtime.
- `testing/`: application-neutral deterministic utilities (manual clock and scripted LLM); avoid adding vendor/adapter behavior here.

## Other major directories

### `workers/`

- `_runtime.py`: shared worker bootstrap, logs, metrics endpoint, signal-driven graceful shutdown, periodic loop, and leader loop.
- `agent_worker.py` and `ingest_worker.py`: queued agent and ingestion work.
- `reaper_worker.py`, `reconciliation_worker.py`, and `retention_worker.py`: periodic expiry/reaping, usage/outbox reconciliation, and retention/governance tasks.
- `__init__.py`: package marker.

Read the worker module, then `_runtime.py`, then the shared leased runner and application use case it invokes. Worker processes build the same application container as the API.

### `tests/`

- `conftest.py`: shared fixtures; inspect it to learn how tests construct an app/container and isolate time or adapters.
- `unit/`: focused feature tests and architecture rule checks. Common starting tests include `test_chat_and_rag.py`, `test_agent_supervisor.py`, `test_settings.py`, and `test_architecture.py`.
- `contract/`: reusable port behavior suites and adapter contract tests (`suites.py`, `test_*_contracts.py`). Extend these when implementing a new port adapter.
- `integration/`: full flows and tests against live Postgres/pgvector or Redis; inspect skip/service conditions before running.
- `chaos/`: failure-injection tests such as provider outage, worker kill, lease stall, runaway agent, and SSE abort.
- Test fixtures in the family-level `conftest.py` files layer additional setup over the root fixtures.

Use the narrowest applicable test family first. A behavior change often needs a unit test; a port implementation needs contract tests; database or service wiring needs integration coverage; failure-sensitive coordination changes may need chaos coverage too.

### `evals/`

- `harness.py`, `metrics.py`, and `versioning.py`: evaluation execution, scoring, and dataset/run provenance.
- `suites/`: `retrieval_only.py`, `agent_guards.py`, `shadow_diff.py`, and optional `deepeval_rag.py`.
- `runners/ci_gate.py`: CI-facing gate, thresholds, and baseline/regression behavior.
- `cli.py`: dataset/run/config operations.
- `datasets/*.jsonl`: versioned-by-content fixture corpora, gold RAG examples, and adversarial/agent trajectory examples.
- `reports/` and `store/` may be generated/local history; do not mistake their state for source behavior. The configured eval adapter is SQLite by default.

### `deploy/` and `.github/`

- `deploy/k8s/base/`: shared API, worker, migration-job, network policy, service account, and Kustomize definitions.
- `deploy/k8s/overlays/staging/` and `prod/`: environment-specific namespaces and Kustomize patches; production also has ingress configuration.
- `deploy/observability/`: dashboard, PodMonitor, PrometheusRule, and Kustomize resources.
- `.github/workflows/ci.yml`: lint/type checks, tests, eval gate, image smoke/scan, and manifest render checks.
- `.github/workflows/deploy.yml`, `_rollout.yml`, and `security.yml`: deployment orchestration/shared rollout and security scanning. Read workflows before assuming what deploy automation does.

### `docs/`

- `compliance.md`: implemented controls and known gaps; not a certification claim.
- `memory.md`: memory architecture and behavior.
- `runbooks.md`: deploy, rollback, incident and operator procedures.
- `guidance/`: this code-navigation and template-reuse guide.

## Traversal habits that work well

1. Search for a route or CLI command to locate an entry point; follow direct calls instead of reading entire directories.
2. Search for a port name in `domain/ports/`, then find its application use and adapter factory/implementation.
3. For configuration questions, follow YAML key → settings model → validation → registry/container consumer → test.
4. For a database behavior, follow application port → adapter → schema/migration → contract/integration test.
5. For behavior assertions, read the test before or alongside the implementation; fixtures often reveal the intended dependency injection seam.
6. Before deleting or renaming a module, search imports and tests, then run architecture, unit, contract, and relevant integration checks.
