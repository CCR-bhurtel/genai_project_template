# From a working example to a release

Treat the checked-in configuration as a starting point. Give each release an owner, a test tenant, a rollback target and measurable acceptance criteria. Use synthetic data until the identity, retention and provider boundaries have been reviewed.

## Connect a model

For a first end-to-end run use a Chat Completions compatible model that supports streaming and function calls. Set these variables in the **API terminal** using a model name, version and key from your deployment. The default tenant selects the standard tier.

```bash
export GENAI__MODELS__TIERS__STANDARD__PROVIDER=openai
export GENAI__MODELS__TIERS__STANDARD__NAME="$MODEL_NAME"
export GENAI__MODELS__TIERS__STANDARD__VERSION="$MODEL_VERSION"
# Optional for a compatible gateway
# export GENAI__MODELS__TIERS__STANDARD__BASE_URL=https://gateway.example.org/v1
# Provide OPENAI_API_KEY through the environment or a secret manager.
.venv/bin/genai-platform --env local validate-config
make run
```

Set the actual context window, output cap and per-1,000 token prices in [models.yaml](../../configs/models.yaml). Use a new model version when changing behavior. Repeat for premium and every fallback, or remove unused tiers and their tenant/routing references together. Setting an API key alone leaves the fake provider selected. Other provider adapters differ in tool support, token counting and finish reasons. Test the exact combination of provider, model and operation you deploy.

`validate-config` checks settings and adapter names. Production startup additionally refuses any fake model tier. The supplied prod overlay still inherits both fake tiers. Replace the placeholder issuer, audience, JWKS URL, hosts and origins in [prod.yaml](../../configs/environments/prod.yaml). Check environment variables and any rollback overlays under configs/overrides. Use the same settings and release digest for API and workers.

## Choose only the capabilities you need

| Product | First production checks |
|---|---|
| Chat | Validate tenant claims and stream interruption. Confirm proxies disable buffering and their idle timeout exceeds the heartbeat. Test filtered, truncated and empty output. |
| RAG | Choose an embedding model and matching database dimension, check parser limits, reindex after model or chunking changes, verify revocation with two users and two tenants. The hashing embedder and overlap reranker are local baselines. |
| Fixed workflow | Measure total latency and cumulative spend over all stages. Test absent evidence, provider timeout and human edits. Keep external sends separate from drafting. |
| Single agent | Test invalid arguments, tool timeouts, repeated calls and excessive spend. Spend checks occur at step boundaries and an in-flight call can exceed the threshold. Use provider-side limits too. |
| Agent team | Test permitted and forbidden handoffs, missing tools and approval rejection. Model-selected paths can vary. Use a fixed workflow for mandatory steps. |

## Durable state and operations

1. Provision PostgreSQL with pgvector, Redis and secrets per environment. Run migrations once before rolling out. Check backups and restore on a disposable database. Keep Redis persistence and eviction appropriate for queues, leases and checkpoints. Protect these stores as sensitive data.
2. Use JWT verification and deny direct ingress to header-auth services. Restrict management endpoints and metrics at the network boundary. Verify IDP claim mappings and group names against ACLs. New HTTP documents with no ACL are owner-readable. Explicit ACLs replace that default. Strict retrieval denies empty ACLs in stored data.
3. Both agent and ingest worker entry points consume the same queue and dispatch every supported kind. Give both pools the same required adapters and permissions. Use separate queues and routing if you require isolated worker privileges. A local in-memory queue cannot connect separate processes. HTTP 202 means accepted for processing. Check `queued` for duplicates and retain the original ID. Agent completion is recorded in audit. Add an authorized result store and polling endpoint if your product needs asynchronous result delivery.
4. Drain existing queues or upgrade workers before producers. New binary upload jobs use base64 and new consumers still accept old text payloads. Check broker size limits including base64 overhead. For large files use a controlled object store and queue references. Keep side effects idempotent across retries. Vector, lexical and registry updates span multiple operations. Schedule repair/reindex after interrupted writes.
5. Export latency, quota denials, stop reasons, retrieval quality, DLQ depth, outbox backlog and cost. Exercise alerts and rollback with the [runbooks](../runbooks.md). Verify log redaction and deletion across indexes, object stores, backups, checkpoints, traces and exports.

### Reconciliation contract

The [reconciliation worker](../../workers/reconciliation_worker.py) needs a deployment-owned HTTPS service. Set `RECONCILIATION_URL` to its base URL and `RECONCILIATION_TOKEN` to its bearer credential. Without the URL the worker waits, retains unpublished events and skips billing audits. Monitor backlog or disable unused event producers.

- POST `events` receives event_id, topic, payload and created_at as JSON. Deduplicate by the Idempotency-Key header, which equals event_id. Return 2xx only after durable acceptance. Failed events remain pending and will retry. A persistently failing oldest event can stall delivery.
- GET `usage` receives ISO UTC start and end for the previous day, with end excluded. Return a JSON map of every configured tenant to invoiced USD, including zeroes. For the example tenants a valid body is `{"default":0.0,"acme":1.23}`. Reconcile provider attribution and late billing updates with your finance team.

## Verify a candidate

Run from a clean checkout with the examples and dev extras. Use isolated test services. Live tests write database records and Redis keys.

```bash
uv sync --locked --extra dev --extra examples
make validate-config
make check
make up
make integration-live
make eval-ci
make k8s-render
make docker
```

Run the provider smoke tests in staging with limited credentials and a capped budget. Add representative prompts and expected citations to evals/datasets and calibrate thresholds in configs/evals.yaml. Record model versions, prompt labels, dataset versions and latency percentiles. Rehearse a provider outage, rollback, duplicate delivery, rejected approval and data deletion before allowing real users. The offline gate exercises retrieval and agent controls. It cannot certify a provider's answer quality, infrastructure capacity or regulatory compliance.
