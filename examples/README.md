# Runnable project examples

These small examples show how to shape different products on top of the platform without starting from a blank page. The first three are thin clients of the running platform API. The multi-agent sample includes a local API factory with a deterministic scripted model so the handoff is visible without provider credentials.

## Choose a starter

| Example | Build this when… | Runnable project |
|---|---|---|
| Simple GenAI | You need a basic model-backed chat experience. | [simple_genai/](simple_genai/README.md) |
| RAG | Answers should be grounded in a private/curated document collection. | [rag/](rag/README.md) |
| Single agent | You need bounded tool use, but not a team of agents. | [single_agent/](single_agent/README.md) |
| Multi-agent | You need specialized agents and explicit handoff paths. | [multi_agent/](multi_agent/README.md) |

## Shared setup

From the repository root, install the project and run its API:

```bash
make install
make run
```

Run example modules from the repository root in the active `.venv`:

```bash
.venv/bin/python -m examples.simple_genai.app "Explain what this service does"
.venv/bin/python -m examples.rag.app "What is the support response target?"
.venv/bin/python -m examples.single_agent.app "Find the response target and summarize it"
```

The local API uses deterministic fake model tiers and in-memory defaults. The RAG example indexes its sample data in the API process; restart the API and run it again to rebuild that in-memory index. Local header-auth identity is only appropriate for a server bound to localhost. Do not expose the development service publicly.

Optional client environment variables:

| Variable | Default | Purpose |
|---|---|---|
| `GENAI_API_URL` | `http://127.0.0.1:8000` | API URL for client examples. |
| `GENAI_EXAMPLE_TENANT` | `default` | Development tenant header. |
| `GENAI_EXAMPLE_USER` | `example-user` | Development user header. |
| `GENAI_EXAMPLE_GROUPS` | `eng` | Development group header, used for ACL examples. |
| `GENAI_EXAMPLE_BEARER_TOKEN` | unset | Optional bearer token for an API configured with JWT auth; if present, header identity values are not sent. |

## Tunable design checklist

Before using an example as a real product, make these decisions intentionally:

- **Model:** provider, model tier, allowed providers, credentials, context/output limits, temperature, timeouts, retries, and spend limits.
- **Data:** tenant isolation, document ACLs, source/retention rules, PII handling, and whether prompts/responses may be logged or sent to external processors.
- **Retrieval:** parser types, chunking/profile, embedding model/dimensions, vector/lexical strategy, top-k, reranking, citations, and index refresh lifecycle.
- **Agents:** tool allowlist, JSON schemas, risk level, authorization, approvals, retries/idempotency, max steps/tool calls, wall-clock deadline, and maximum spend.
- **Runtime:** sync vs queue/worker, concurrency, persistent adapters, authentication, environment settings, health checks, alerts, and deployment values.

For detailed project traces, configurable options, recommended file changes, and feature growth paths, read [Project-type guidance](../docs/guidance/project-types.md). The broader repository map remains in [docs/guidance/](../docs/guidance/README.md).
