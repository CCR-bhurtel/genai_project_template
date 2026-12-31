# GenAI Platform

A production-oriented, hexagonal FastAPI platform for building secure GenAI applications. It includes chat and RAG APIs, model routing, guardrails, memory, agent tools, eval gates, audit controls, and resilience patterns with swappable adapters.

## What is included

- **Chat and RAG:** Streaming chat, document ingestion, hybrid retrieval, reranking, citations, feedback, and response metadata.
- **Agent workflows:** Step limits, tool-call budgets, stalls and ping-pong detection, checkpoints, approvals, leases, retries, and dead-letter handling.
- **Model gateway:** Tier routing, canaries, provider fallbacks, circuit breakers, bulkheads, caching, rate limits, and usage settlement.
- **Guardrails:** Input, retrieval, tool, output, and ingest controls with PII handling and prompt-injection detection.
- **Memory:** Short-term, episodic, semantic long-term, and graph memory adapters.
- **Governance:** Prompt versioning and labels, immutable eval datasets, hash-chained audit logs, privacy export/erasure, retention, and legal holds.
- **Observability:** Structured logs, Prometheus metrics, tracing hooks, health/readiness endpoints, dashboards, alerts, and Kubernetes probes.

## Requirements

- Python 3.12+
- `uv` (recommended)
- Docker Desktop or Docker Engine (optional; for Postgres and Redis)
- kubectl and kustomize (optional; for Kubernetes deployment)

## Quick start

The local environment uses deterministic fake models and in-memory adapters, so it can run without external providers or databases.

```bash
make install
make run
```

The API is available at `http://localhost:8000`. Interactive documentation is available at `http://localhost:8000/docs`.

### Run the five Streamlit applications

With the API running, use another terminal at the repository root.

```bash
make install-examples
make ui
```

Open [the local workspace](http://127.0.0.1:8501). Try streaming chat, document Q&A, calculator-based cost estimation, a research and editing team, or the support desk workflow. All five call the same FastAPI application. The workspace uses one server identity and is intended for local use.

- [Walk through the examples](examples/README.md)
- [Start a project by application type](docs/guidance/project-types.md)
- [Connect providers and prepare a release](docs/guidance/production.md)

Production startup rejects fake model tiers. The checked-in production overlay requires real model, identity and infrastructure configuration.

Useful health endpoints (metrics require the Prometheus adapter)

```text
/livez
/readyz
/metrics
```

## Start backing services

Postgres and Redis are optional for local development. Start them with Docker Compose:

```bash
make up
```

- Postgres: `localhost:5432`
- Redis: `localhost:6379`

Stop the services and remove their data volumes:

```bash
make down
```

## Configuration

Configuration is YAML-based and loaded in layers:

1. `configs/base.yaml`
2. Feature configuration from `configs/*.yaml`
3. Tenant configuration from `configs/tenants/*.yaml`
4. Environment configuration from `configs/environments/*.yaml`

Select an environment with `GENAI_ENV`:

```bash
GENAI_ENV=staging make run
```

Environment variables override nested YAML keys using double underscores:

```bash
GENAI__POSTGRES__DSN='postgresql://...' \
GENAI__REDIS__URL='redis://localhost:6379/0' \
make run
```

Validate configuration for all environments:

```bash
make validate-config
```

Print effective configuration with secrets masked:

```bash
genai-platform --env local print-config
```

See `configs/base.yaml` for the complete adapter registry and platform defaults. Provider credentials are named in `configs/models.yaml` and can be supplied through environment variables.

## Common commands

```bash
make fmt             # Format and lint-fix Python sources
make lint            # Run Ruff
make typecheck       # Run strict MyPy checks
make test            # Run unit and contract tests
make integration     # Run integration tests
make chaos           # Run chaos/failure-injection tests
make check           # Run lint, typecheck, unit, contract, and chaos tests

make eval-ci         # Run the CI eval gate
make eval-nightly    # Run the expanded nightly eval suite
make migrate         # Apply database migrations
make k8s-render      # Render and validate Kubernetes overlays
```

## Operator CLI

The installed `genai-platform` command provides common operational actions:

```bash
genai-platform --env prod validate-config
genai-platform load --file documents.jsonl
genai-platform reindex --tenant acme
genai-platform prompts list --tenant acme
genai-platform retention
genai-platform privacy export --tenant acme --subject user-123
genai-platform privacy erase --tenant acme --subject user-123
genai-platform replay-dlq --limit 100
genai-platform reap
```

Run `genai-platform --help` for the full command interface.

## Workers

Workers can be started individually:

```bash
make worker-agent
make worker-ingest
make worker-reaper
make worker-reconcile
make worker-retention
```

A single-process local setup does not require running these workers for basic chat and RAG use. Distributed deployments should run each worker according to the Kubernetes manifests in `deploy/k8s/`.

## Eval suite

Eval datasets and reports live under `evals/`.

```bash
make eval-ci
make eval-nightly
python -m evals.cli datasets list
python -m evals.cli runs list
```

The CI gate compares suites against recorded baselines and can fail a build on metric regressions.

## Docker

Build API and worker images:

```bash
make docker
```

Or build the targets directly:

```bash
docker build --target api -t genai-platform-api:dev .
docker build --target worker -t genai-platform-worker:dev .
```

## Kubernetes

Render Kubernetes overlays:

```bash
make k8s-render
```

Deployment topology, observability resources, network policies, autoscaling, PodMonitors, and alert rules are under `deploy/k8s/` and `deploy/observability/`.

## Project layout

```text
configs/                 YAML configuration and environment overlays
src/genai_platform/      Application source
  adapters/              FastAPI, CLI, providers, databases, queues, and other adapters
  application/           Application services and orchestration
  bootstrap/             Settings loading and dependency composition
  domain/                Domain models and policies
  obs/                   Logging, metrics, and tracing
workers/                 Background worker entry points
evals/                   Eval suites, datasets, runners, reports, and CLI
tests/                   Unit, contract, integration, and chaos tests
deploy/                  Kubernetes and observability manifests
docs/                    Compliance and operational runbooks
examples/               Streamlit workspace and CLI clients for FastAPI
```

## Documentation

- `docs/compliance.md` - implemented compliance controls and known gaps
- `docs/memory.md` - memory architecture and APIs
- `docs/runbooks.md` - deployment, rollback, and incident procedures
- `docs/guidance/` - repository map, feature traces, and guide for adapting this template
- `examples/` - chat, RAG, single-agent, multi-agent and fixed workflow starters

## License

Add a license file and update this section with the project license.
