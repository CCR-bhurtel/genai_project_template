# Starting a project from this template

Use this repository as an architectural and operational reference, not as a requirement to ship every capability in it. Decide which platform capabilities your product needs, then keep the smallest coherent set of layers, tests, configuration, and deployment assets that supports those needs.

## Phase 0: establish scope and ownership

Before changing code, write down:

- The product's primary user journey and API/worker entry points.
- Whether it needs chat, retrieval, ingestion, agents/tools, memory, or only a subset.
- Tenancy and identity assumptions; who authenticates users and how authorization is derived.
- Model providers, data processors, deployment regions, data retention, audit needs, and expected traffic/cost limits.
- Which environments and infrastructure you will support.
- Which quality requirements will be checked by unit, contract, integration, chaos, or eval gates.
- The license/attribution obligations for reusing this code. The current root README has a placeholder, so resolve project licensing before redistribution.

Do not begin by renaming every occurrence of `genai-platform`. First establish a working baseline, pick a vertical slice, then rename/update package metadata and deployment identity as a deliberate project-wide change.

## Phase 1: baseline the template

1. Read the root README, this guidance, `pyproject.toml`, `Makefile`, and the local config overlay.
2. Install the dev extra and run the narrow checks you expect to preserve. `make install` creates a Python 3.12 virtual environment with uv; use `make test` for unit and contract coverage, and `make check` for the fuller local gate.
3. Run config validation and inspect the effective settings for the intended environment. Understand adapter choices before running with services.
4. Exercise one local API flow using the fake model and local adapters. Confirm startup and readiness before adding a real provider or database.
5. Record baseline test/eval reports and any failures that are part of the starter state. Do not silently interpret an existing artifact/report as current source behavior.

The local environment is meant for development. It uses deterministic fake model tiers and local adapter defaults, but eval storage defaults to SQLite. `.env.example` is a reference file: the application does not load it automatically. Export needed variables in the shell or inject them through the container/orchestrator.

## Phase 2: choose the smallest starting surface

| If the new product needs… | Start by studying… | Likely retained layers |
|---|---|---|
| Simple model-backed API | `adapters/inbound/http/fastapi/`, `application/use_cases/chat_stream.py`, `domain/ports/llm.py`, `bootstrap/` | HTTP, domain, application, model adapter, config, focused tests |
| Retrieval over private documents | RAG and ingestion use cases, ACL guard, document/vector ports, parser/chunker/vector adapters | Above plus ingest, ACL/security, index persistence, document API/worker, retrieval evals |
| Long-running jobs | queue/lease ports, leased runner, worker runtime and chaos tests | Worker entry points, queue adapter, idempotency/retry/DLQ behavior, coordination tests |
| Agents and tools | agent supervisor, tool registry/gate/approvals, budget/deadline/loop guards | Tool policies, approval routes/storage, agent worker, unit and chaos tests |
| Durable multi-tenant operations | tenant/auth policy, persistent stores, audit/privacy/retention, migration and deployment assets | Production identity, persistence, audit, retention worker, migration/job/runbook coverage |

Do not remove a subsystem solely because it is not part of the first feature. First check whether the container, shared ports, routes, tests, configuration, migrations, evals, and deployment manifests depend on it.

## Phase 3: implement one vertical slice

For each product feature, work in this order and keep the change narrowly scoped:

1. **Define behavior and boundaries.** Describe input, output, failure cases, authorization, idempotency, cost/latency constraints, and expected telemetry.
2. **Add or adjust domain types and policy** in `src/genai_platform/domain/models/` and `domain/policies/` when the concept/rule should be transport- and vendor-neutral. Do not put FastAPI or SDK types here.
3. **Define the port** in `src/genai_platform/domain/ports/` if the workflow needs a new external capability. Make the interface small and describe error/timeout/idempotency behavior.
4. **Implement application orchestration** in `src/genai_platform/application/` (usually a use case or focused service) against the domain port. Keep transport parsing and external client construction out of this layer.
5. **Add the outbound adapter** in `src/genai_platform/adapters/outbound/` only for an actual integration. Add optional dependency metadata to `pyproject.toml` if needed; avoid making an optional SDK mandatory for local/default use.
6. **Wire configuration.** Add a typed setting/validation in `bootstrap/settings.py`, YAML defaults/overlays in `configs/`, and a registry factory in `bootstrap/registry.py` if it is selectable. Wire shared resources/lifecycle in `bootstrap/container.py` only when needed.
7. **Expose the feature** through an inbound route, CLI, or worker entry point. Keep the route/command focused on transport, auth, serialization, and dispatch.
8. **Test each boundary.** Add unit behavior tests; contract tests for new port implementations; integration tests for real backend wiring; chaos tests for coordination/failure-sensitive behavior; eval examples for quality-sensitive model/retrieval behavior.
9. **Update operations.** Change migration/schema, Docker extras, Kubernetes, observability, runbooks, `.env.example`, and README only if the feature changes those contracts or operations.
10. **Run checks and inspect the diff.** Revisit the architecture test, config validation, tests for the changed layer, and complete CI-equivalent checks appropriate to your changes.

If no new port or adapter is required, do not introduce one just for symmetry. Follow the existing seam that best matches the new behavior.

## What to change first for a new product

### Identity and product naming

- Update package/project metadata in `pyproject.toml`, API title/version in `adapters/inbound/http/fastapi/app.py`, service names in `configs/`, Docker labels, metrics/telemetry names, manifests, dashboard names, and README/docs.
- Search the entire repository for the old product/package identifiers before considering the rename done.
- Choose auth behavior intentionally. `headers` mode trusts an authenticating gateway; it is not proof of identity by itself. Production config should use JWT/OIDC or another explicitly trusted identity boundary and project-specific claims/roles.

### Product behavior

- Replace or extend the example domain models, policies, prompts, tools, agent catalog, and use cases.
- Add routes only when a product-facing HTTP capability is required; follow the existing dependency/auth/error-handling conventions.
- Keep provider-specific behavior inside outbound adapters. Update model tier/provider configuration and install its optional extra before enabling it.

### Configuration and secrets

- Define defaults in the relevant `configs/*.yaml` and typed validation in `bootstrap/settings.py`.
- Add environment overlays for actual target environments; do not rely on the sample hostnames or credentials in the repository.
- Copy `.env.example` to a local untracked file only as a personal workflow if desired, but remember that the application does not parse dotenv files. Use environment injection/export.
- Use secret-manager/runtime injection for keys. Do not put live credentials into YAML, source, image layers, tests, or committed env files.

### Storage and schema

- Decide which ports need durable implementations and which can remain in-memory.
- Choose a database before editing migrations. If you retain Postgres, keep `postgres/schema.py`, Alembic revisions, adapter code, and integration tests consistent.
- Use expand/migrate/contract for deployed schemas where old and new processes can overlap. Test fresh database setup as well as upgrades.
- Remove or revise data retention, export/erasure, legal-hold, audit, and backup claims unless the derived project implements and verifies them.

### Tests, evals, and operations

- Rename/update tests with the domain behavior; preserve tests that validate architectural boundaries and adapter contracts you continue using.
- Replace sample eval corpora with representative, rights-cleared product data. Define quality metrics/thresholds before making the CI gate authoritative.
- Update deployment namespace, image paths, ingress/TLS, JWT, secrets, resource sizes, network policy selectors, probes, metrics, alerts, and dashboards.
- Rewrite runbooks, compliance statements, README claims, and service ownership to match what actually ships. Retain known-gap sections; do not inherit claims from the template by default.

## Keep, adapt, or remove

### Usually keep when using this architecture

- `domain/ports` and the inward dependency rules.
- A single composition root (`bootstrap/container.py`) and validated settings.
- Deterministic fake adapters and focused test utilities for local work.
- Contract suites for each retained port implementation.
- Health/readiness, graceful shutdown, secret handling, and safe error/logging behavior appropriate to the deployment.

### Adapt to the product and organization

- The domain models, policies, use cases, API shape, tools, and prompts.
- Provider/model tiers, tenant settings, guardrails, retention, eval datasets/thresholds, logging and telemetry.
- Worker topology, persistence adapters, schema, deployment manifests, release workflow, and runbooks.

### Remove only as a coordinated change

- Unused adapters and their optional dependency extras.
- Unused routes, services, ports, configuration keys, tests, eval suites, SQL tables/migrations, worker processes, and Kubernetes resources.
- Example tenant/provider configs or docs that do not apply.

For deletions, search all references and make sure no registry, container, migration, test fixture, worker, workflow, or deployment manifest still expects the removed module/capability.

## Suggested milestone gates

1. **M0 — runnable fork:** project identity/license decided, local install and fake-backed API work.
2. **M1 — first user journey:** one feature works end to end with unit and API coverage.
3. **M2 — real integration:** one selected provider/storage backend configured, with contract and integration tests.
4. **M3 — production boundary:** identity, secret injection, migrations, health/readiness, logs/metrics, graceful shutdown, and deployment values reviewed.
5. **M4 — quality and operations:** eval gate, alerts/dashboards, backup/retention/privacy review, rollback and incident runbooks.

Do not describe a milestone as production-ready solely because the API starts or tests pass; identity, provider/data handling, operational controls, and organization-specific compliance obligations require separate review.
