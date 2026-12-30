# Follow features through the code

Use these traces as a reading map, not as a guarantee that every optional branch runs in every configuration. Start at the inbound boundary, follow the application service, identify the ports it calls, and finish at the selected adapter and tests.

## API process startup and one request

1. `make run` invokes Uvicorn with `create_default_app` in [app.py](../../src/genai_platform/adapters/inbound/http/fastapi/app.py).
2. The factory loads typed settings and configures logging, then `create_app()` creates the FastAPI application and registers its lifespan, middleware, error handlers, and routers.
3. The lifespan in [lifespan.py](../../src/genai_platform/bootstrap/lifespan.py) builds the container once, installs drain/readiness state, and closes resources during shutdown.
4. [container.py](../../src/genai_platform/bootstrap/container.py) obtains selected implementations from [registry.py](../../src/genai_platform/bootstrap/registry.py), creates shared pools when needed, and assembles use cases and services.
5. A route receives its container and principal through [dependencies.py](../../src/genai_platform/adapters/inbound/http/fastapi/dependencies.py). Identity is handled through the configured identity port; tenant tier/policy are resolved server-side.
6. The route validates/translates the transport request, calls an application service, and turns its result into an HTTP response or stream. Middleware handles cross-cutting concerns such as request IDs, body limits, security headers, drain tracking, and metrics.

Read [app.py](../../src/genai_platform/adapters/inbound/http/fastapi/app.py), [lifespan.py](../../src/genai_platform/bootstrap/lifespan.py), [container.py](../../src/genai_platform/bootstrap/container.py), then one route and its test. This sequence explains how the system is built before exploring request details.

## Chat request / streaming response

Start at [routes/chat.py](../../src/genai_platform/adapters/inbound/http/fastapi/routes/chat.py), then follow into [chat_stream.py](../../src/genai_platform/application/use_cases/chat_stream.py).

The chat service coordinates application behavior rather than making provider SDK calls directly. Depending on configuration and request policy, it can:

- authenticate/authorize via the inbound dependency path and resolve tenant policy;
- apply input and output guardrails and select/version a prompt;
- optionally assemble memory/context;
- resolve a model through the gateway and configured provider tier/fallback chain;
- apply deadlines, concurrency/retry/breaker behavior and usage reservations/settlement;
- stream events through the route's SSE response adapter and record usage/telemetry/response metadata.

Useful follow-on reads:

- [llm_gateway.py](../../src/genai_platform/application/resilience/llm_gateway.py) and `resilience/` for provider routing and resilience policies.
- `application/security/guardrails.py` and `bootstrap/ai_security.py` for guardrail orchestration and detector wiring.
- `domain/ports/llm.py`, `quota.py`, `prompts.py`, `memory.py`, and `telemetry.py` for capabilities the workflow needs.
- `adapters/outbound/llm/` and `adapters/outbound/ratelimit/` for selected implementations.
- [test_chat_and_rag.py](../../tests/unit/test_chat_and_rag.py), [test_llm_gateway.py](../../tests/unit/test_llm_gateway.py), and [test_resilience.py](../../tests/unit/test_resilience.py) for expected behavior.

When adding a chat feature, decide whether it belongs in the route (transport only), application service (workflow), domain policy/model (transport/vendor-neutral rule), or adapter (external integration). Then test the behavior at that seam.

## RAG answer: retrieval to cited output

Start at [routes/rag.py](../../src/genai_platform/adapters/inbound/http/fastapi/routes/rag.py), then [rag_answer.py](../../src/genai_platform/application/use_cases/rag_answer.py). Follow its call to [retrieval.py](../../src/genai_platform/application/use_cases/retrieval.py).

The retrieval path is assembled from embedding, vector, and lexical ports. Depending on the configured mode, retrieval can use dense or lexical results or combine rankings. ACL filtering is a separate application concern; inspect the guard and test expectations rather than assuming a database filter alone is sufficient. The answer use case then selects/uses context, packs citations within a token budget, calls the model gateway, and validates the answer/citations and guardrails before the route serializes it.

Read alongside:

- `application/context/packer.py` and `compactor.py` for context assembly and budgeting.
- `application/guards/acl_guard.py` for tenant/document visibility enforcement.
- `domain/models/rag.py`, `documents.py`, and `domain/ports/vector.py` for the shared contracts.
- `adapters/outbound/vector/` for in-memory, BM25, hybrid, pgvector, and Qdrant implementations.
- [test_chat_and_rag.py](../../tests/unit/test_chat_and_rag.py) and [test_storage_contracts.py](../../tests/contract/test_storage_contracts.py).

A retrieval change should be checked for authorization/tenant isolation, ranking quality, citation integrity, latency, and fallback behavior—not only whether a query returns documents.

## Document ingestion and reindexing

Follow an ingestion entry point in [routes/ingest.py](../../src/genai_platform/adapters/inbound/http/fastapi/routes/ingest.py) or [routes/documents.py](../../src/genai_platform/adapters/inbound/http/fastapi/routes/documents.py), then [ingest_pipeline.py](../../src/genai_platform/application/use_cases/ingest_pipeline.py).

Trace the pipeline through document parsing, safety/PII policy, chunking, embedding, indexing, document registry/index profile, and any queued job/outbox work. The configured parser list is built in the container; adapters are in `adapters/outbound/parsers/`. Chunking and Markdown helpers live in `application/ingestion/`. Search indexing is represented by vector/lexical ports and their adapters.

Then inspect [ingest_worker.py](../../workers/ingest_worker.py) for asynchronous job handling and the reindex path. Reindexing depends on index-profile metadata so document content can be rebuilt under a changed embedding/chunking configuration.

Relevant tests include [test_end_to_end.py](../../tests/integration/test_end_to_end.py), storage contracts, and ingestion-related cases in the unit test suite. For a parser change, include malformed/unsupported input and security-sensitive content in tests.

## Agent request, tools, approval, and queued execution

For the synchronous API boundary, begin at [routes/agents.py](../../src/genai_platform/adapters/inbound/http/fastapi/routes/agents.py), then inspect [agent_supervisor.py](../../src/genai_platform/application/use_cases/agent_supervisor.py), `application/tools/`, and `application/guards/`.

- Agent definitions/catalog and tool registration determine available agents/tools.
- Tool gate and approval service enforce policy and can pause risky actions for human review.
- Loop/budget/deadline guards bound execution; checkpoints and leases support resumability and coordination.
- The HTTP route may enqueue longer work; [agent_worker.py](../../workers/agent_worker.py), [leased_runner.py](../../src/genai_platform/application/jobs/leased_runner.py), and [workers/_runtime.py](../../workers/_runtime.py) show worker execution and shutdown behavior.

Read [test_agent_supervisor.py](../../tests/unit/test_agent_supervisor.py), [test_agent_guards.py](../../tests/unit/test_agent_guards.py), [test_tools_approvals.py](../../tests/unit/test_tools_approvals.py), and the chaos tests for runaway loops, lease stalls, and worker termination. When introducing a tool, review its schema, authorization, risk level, side effects, timeout, approval needs, and replay/idempotency behavior.

## Configuration to adapter instance

Follow one config value from YAML all the way to use:

1. YAML key in `configs/`.
2. Corresponding typed field/validator in [settings.py](../../src/genai_platform/bootstrap/settings.py).
3. Config load and merge path in `load_raw_config()` / `load_settings()`.
4. Adapter name mapping and validation in [registry.py](../../src/genai_platform/bootstrap/registry.py).
5. Shared resource and object wiring in [container.py](../../src/genai_platform/bootstrap/container.py).
6. Consumer in an application service.
7. Adapter implementation under `adapters/outbound/` and behavior tests.

The settings model is strict about unknown keys. Environment overrides use nested `GENAI__SECTION__KEY` names. Provider/API keys may instead be read by provider adapters using the key name configured in model settings. `.env.example` is documentation for variables; Pydantic settings explicitly does not use a dotenv source here.

When adding a configurable backend, make sure names agree across the settings type, YAML, registry validation/factory, optional dependency extra, adapter implementation, and tests. If it needs a shared pool, add resource setup/cleanup to the composition layer rather than creating unmanaged clients inside use cases.

## Persistence and migration path

For a persistent capability, start with its domain port and the application use, then inspect its outbound implementation. Shared Postgres stores and schema are under `adapters/outbound/postgres/`; vector and memory adapters also have focused modules of their own.

- `schema.py` is the current schema helper used by automatic schema setup.
- `migrations/versions/` contains Alembic revisions; `alembic.ini`, migration `env.py`, and `bootstrap/migrate.py` connect the CLI to them.
- `postgres/stores.py`, `memory_store.py`, `vector/pgvector.py`, `ledger/`, and other adapter modules provide specialized persistence behavior.
- `configs/environments/local.yaml` and the base defaults use local adapter choices; staging/production select more external/persistent services.
- `make migrate` invokes the CLI migration command. Production deployments also have a Kubernetes migration Job.

Before changing schema: understand both fresh-install and upgrade paths; update the schema and migration history coherently; consider old and new app versions running concurrently; test upgrade/downgrade where supported; and prefer expand/migrate/contract changes. See [runbooks.md](../runbooks.md) for deployment assumptions.

## Worker lifecycle and coordination

A worker module is an executable entry point; shared lifecycle mechanics are in [workers/_runtime.py](../../workers/_runtime.py). Each worker loads settings and builds the application container, then owns a queue/periodic loop. The runtime arranges signal handling, a graceful-stop window, telemetry flush, and resource close. Some periodic tasks use a leader lease so only one replica performs a sweep at a time.

To understand a job: follow API enqueue → queue/outbox port → worker consumer → leased runner/handler → application use case → result/retry/DLQ path. Check worker kill/lease chaos tests when editing claims, heartbeat, fencing, or shutdown behavior.

## Evaluation and quality gates

- `evals/datasets/`: inputs/gold examples and adversarial trajectories.
- `evals/suites/`: suite-specific runners and metrics.
- `evals/harness.py` and `metrics.py`: execution and scoring mechanics.
- `evals/versioning.py`: dataset/config/run provenance helpers.
- `evals/runners/ci_gate.py`: threshold and optional baseline gate.
- `evals/cli.py`: operator/developer CLI for eval artifacts.
- `configs/evals.yaml`: suite thresholds and eval behavior.
- `tests/unit/test_evals.py`: test expectations for eval machinery.

Treat datasets and thresholds as product-quality assets. A new task family should include examples for success, failure, edge cases, and adversarial behavior where relevant; update thresholds only with a reason and evidence.

## Build and deployment path

1. `Dockerfile` builds the API and worker targets, copies the runtime configuration/workers/eval code, and sets a non-root runtime user.
2. `deploy/k8s/base/` declares shared workload/security/network/migration resources.
3. `deploy/k8s/overlays/staging/` and `prod/` customize deployment values. Production also includes ingress.
4. `deploy/observability/` contains scrape/alert/dashboard resources.
5. `.github/workflows/ci.yml` validates code/tests/evals/images/manifests; `deploy.yml` and `_rollout.yml` orchestrate release behavior.

Before a real deployment, replace sample image registries, hostnames, TLS settings, JWT issuer/audience/JWKS, secret injection, network-policy selectors, storage credentials, and sizing. Never infer that a checked-in example value is safe for production.
