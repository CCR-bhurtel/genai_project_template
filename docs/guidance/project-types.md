# Build different project types from this template

Use this guide to choose a project shape, run its working example, and follow the code paths you will customize. All five applications share a FastAPI runtime for identity, routing, guardrails, budgets and storage.

## Start with the shared platform

From the repository root:

```bash
uv sync --locked --extra dev --extra examples
make run
```

This starts the platform API locally at `http://127.0.0.1:8000`. Run `make ui` in a second terminal and open [Streamlit](http://127.0.0.1:8501). The CLI commands below are additional ways to exercise the endpoints. Examples use the local configured fake provider and do not require provider credentials. The RAG example indexes data into the selected local in-memory adapters, so rerun ingestion after restarting the API.

- Browse all samples at [examples/README.md](../../examples/README.md).
- Shared request/identity helper: [examples/_shared/client.py](../../examples/_shared/client.py).
- Project-by-project executable code and tunables: [simple GenAI](../../examples/simple_genai/README.md), [RAG](../../examples/rag/README.md), [single agent](../../examples/single_agent/README.md), [multi-agent](../../examples/multi_agent/README.md).
- Use development header identity only while the API is bound to localhost. For real deployments, configure trusted gateway identity or JWT/OIDC, enforce role/tenant policy, and supply credentials via a secret manager. A `.env` file is not automatically loaded by this app.

## Which project type should I build?

| Choose… | If… | Main building block | Example |
|---|---|---|---|
| Simple GenAI | You need a model response to user input and little else. | Chat use case and model gateway. | [examples/simple_genai](../../examples/simple_genai/README.md) |
| RAG | Responses must be informed by a controlled corpus and cite evidence. | Ingestion pipeline, retrieval, ACL and grounded answer use case. | [examples/rag](../../examples/rag/README.md) |
| Single agent | The model must select from a small set of tools and complete a bounded task. | Agent supervisor, tool registry/gate, budget/loop guards. | [examples/single_agent](../../examples/single_agent/README.md) |
| Multi-agent | Distinct roles need to pass work between one another. | Agent catalog plus supervisor-managed handoff graph. | [examples/multi_agent](../../examples/multi_agent/README.md) |
| Fixed workflow | The same stages must run in a defined order with explicit stop conditions. | RAG, drafting and review. | [Support desk](../../examples/complex_genai/README.md) |
| Hybrid product | A user journey needs more than one of these. | Compose the existing application services; do not duplicate model/security plumbing. | Start with one sample and add one capability at a time. |

**Important:** this platform's multi-agent behavior is sequential handoff, not parallel execution. If you need concurrent agent tasks, design a separate orchestration layer with explicit cancellation, state merge/conflict, budget accounting, and failure semantics.

## Start a new application

1. Create a repository from the template and run the local smoke test in [examples](../../examples/README.md). Keep a copy of the passing eval report for comparison.
2. Write one acceptance case and one refusal or failure case. Define whose data is visible, the expected answer format, a latency target and a spend budget.
3. Copy the closest `examples/<type>/ui.py` to a new package and register its render function in [examples/app.py](../../examples/app.py). Keep browser state in Streamlit and call the shared client. Add an API route only for a new business operation.
4. Put orchestration under `src/genai_platform/application/use_cases`. For external systems define a domain port, implement an outbound adapter and wire it in bootstrap. Keep provider keys, tool permissions and tenant policy on the server.
5. Extend [the UI integration test](../../tests/integration/test_workspace.py), then run the [release checks](production.md). Remove sample roles, prompts, tenants, routes and fixtures your application does not need.

## 1. Simple GenAI application

Start with [Chat](../../examples/simple_genai/ui.py). Customize chat.system, cap history and decide how long to retain feedback. Verify that a cancelled stream leaves history unchanged and a correction references the correct response ID.

### What you build

A small chat interface that sends messages to the configured model and returns text plus metadata. The CLI companion uses JSON chat. Like the streaming page, it calls the platform API rather than reimplementing auth, routing, guardrails, and spend accounting.

### Run the project

```bash
make run
.venv/bin/python -m examples.simple_genai.app "Explain this project in two sentences"
```

### File trace

```text
examples/simple_genai/app.py
  → examples/_shared/client.py
  → adapters/inbound/http/fastapi/routes/chat.py :: POST /v1/chat
  → application/use_cases/chat_stream.py :: ChatService.complete
  → application/resilience/llm_gateway.py :: route / fallback / resilience
  → domain ports (LLM, quota, cache, prompts, telemetry)
  → adapters/outbound/llm/<provider> + selected supporting adapters
```

Read [chat route](../../src/genai_platform/adapters/inbound/http/fastapi/routes/chat.py), [chat service](../../src/genai_platform/application/use_cases/chat_stream.py), [gateway](../../src/genai_platform/application/resilience/llm_gateway.py), [message contracts](../../src/genai_platform/domain/models/messages.py), and [unit tests](../../tests/unit/test_chat_and_rag.py). The application layer owns the workflow; the route owns HTTP serialization; provider SDK details stay in outbound adapters.

### Tunable options

| Concern | Current seam | Options to choose |
|---|---|---|
| User input/response | `ChatBody` in the chat route | Message roles and count, max body size, response metadata, error contract. |
| Persona/prompt | `configs/prompts.yaml`, `configs/base.yaml` (`chat.system_prompt_name`) | Trusted system prompt, version labels, tenant override, prompt testing. The platform rejects client system overrides by default. |
| Model | `configs/models.yaml` and `configs/base.yaml` (`models.routing`) | Provider/model, tiers, context/output limits, price, allowed tiers, canary, fallback. |
| Sampling | Request `temperature` | Keep deterministic temperature if exact caching is desired; validate quality at nonzero values. |
| Spend/rate | Tenant YAML and `configs/base.yaml` (`tenants`, `rate_limiter`, `leases`) | RPM/TPM, concurrency, per-tenant budget, maximum response tokens. |
| Latency/reliability | `timeouts` and `resilience` sections | Connect/first-token/read/total timeout; retries, circuit breaker, bulkhead. |
| Conversation | `session_id` plus `memory` settings | Decide what history is sent, where stored, retention/forgetting, tenant and user isolation. |
| Streaming | `POST /v1/chat/stream` | SSE heartbeat, disconnect cancellation, proxy buffering, client reconnection semantics. |
| Provider secrets | `.env.example` + runtime secret injection | Provider-specific credentials; never commit live values. `.env.example` is not auto-loaded. |

### Build steps

1. Start with the CLI sample and inspect the request/response contract.
2. Replace CLI input with your own inbound interface (web API, app backend, or UI) while retaining the platform route or calling the application service through a deliberate integration seam.
3. Set a trusted prompt and model tier in configuration; keep system instruction control server-side.
4. Add only needed features: session history, memory, feedback, streaming, or structured output.
5. Add unit/API tests for empty input, validation, authorization, provider failure, streaming disconnect, usage, and prompt safety.
6. Configure real provider/deployment only after local behavior and spend policy are tested.

## 2. RAG application

Start with [Knowledge base](../../examples/rag/ui.py). Replace sample upload with a controlled source, define ACLs and test a private document with a second user. For file parsers use POST /v1/documents. For text that is already extracted use POST /v1/ingest.

### What you build

An ingestion-to-answer workflow: accepted documents are parsed and guarded, split into indexed chunks, retrieved with user access applied, and supplied as constrained context to an answer model with citations. The runnable sample synchronously indexes a Markdown file, asks one question, and displays citations.

### Run the project

```bash
make run
.venv/bin/python -m examples.rag.app "What response target is stated in the guide?"
```

### File trace

```text
examples/rag/app.py + data/knowledge.md
  → POST /v1/ingest (routes/ingest.py)
  → application/use_cases/ingest_pipeline.py
  → parser → guardrails → chunker → embedder → vector/lexical indexes + document registry

question
  → POST /v1/rag/answer (routes/rag.py)
  → application/use_cases/rag_answer.py
  → application/use_cases/retrieval.py → ACL filter → optional reranker
  → context packer → model gateway → citation/guardrail checks
```

Read the [ingest route](../../src/genai_platform/adapters/inbound/http/fastapi/routes/ingest.py), [ingest pipeline](../../src/genai_platform/application/use_cases/ingest_pipeline.py), [RAG route](../../src/genai_platform/adapters/inbound/http/fastapi/routes/rag.py), [answer use case](../../src/genai_platform/application/use_cases/rag_answer.py), [retrieval](../../src/genai_platform/application/use_cases/retrieval.py), [ACL guard](../../src/genai_platform/application/guards/acl_guard.py), and [RAG settings](../../configs/rag.yaml). Continue into `domain/ports/documents.py`, `vector.py`, and outbound parser/vector adapters to understand storage choices.

### Tunable options

| Concern | Current seam | Options to choose |
|---|---|---|
| Source corpus | `examples/rag/data/knowledge.md`, `/v1/ingest` | File formats, provenance, source IDs, update/delete policy, license/rights. |
| Access control | Ingest `acl`, tenant config, ACL guard | User/group/tenant grants; default deny vs broader access; revocation tests. |
| Parsers | `ingest.parsers`, `adapters/outbound/parsers/` | PDF, HTML, Markdown, plain; optional Docling; OCR, size limits, malformed file behavior. |
| Chunking | `rag.chunking` in `configs/rag.yaml` | Strategy, chunk length, overlap, parent chunks, headings, token-aware chunking; reindex when profile changes. |
| Embeddings | `adapters.embeddings`, `models.yaml` | Model/version, vector dimension, provider, batch size, latency and processor approval. Match index and query embeddings. |
| Retrieval | `rag.retrieval` | Dense/lexical/hybrid, candidate count, weights, RRF, top-k; assess latency and relevance using evals. |
| Reranking | `rag.reranker`, `adapters.reranker` | Off, overlap, cross-encoder, external reranker, top-N, timeout. |
| Grounding | `rag.citations`, answer prompt | Citation requirement, minimum citations, abstention language, citation verification. |
| Safety | `guardrails.yaml`, `rag.drop_injected_context`, ingest policies | PII action, prompt injection, untrusted context, fail-closed behavior, audit details. |
| Storage/lifecycle | adapter selection in `configs/base.yaml` and overlays | Memory for demo; persistent pgvector/Qdrant/Postgres for deployment; retention, reindex, backup, deletion. |
| Ingestion mode | `/v1/ingest` `async_mode` | Sync for small local work; async requires shared queue + ingest worker + retry/DLQ handling. |

### Build steps

1. Define corpus ownership, freshness, privacy classification, retention and access rules before indexing.
2. Keep the sample synchronous for initial experiments; establish one document ID and source strategy.
3. Choose parsers and chunking; evaluate multiple chunk sizes using representative questions.
4. Choose embedding and storage adapters; verify dimensions and index-profile/version lifecycle.
5. Exercise ACL isolation, deletion, prompt-injection content, malformed inputs, abstention, and citation correctness.
6. Add a golden retrieval corpus in `evals/datasets/` and thresholds/suites before optimizing retrieval.
7. Introduce async ingestion and reindex workers only when volume/latency needs justify their operational complexity.

## 3. Single-agent application

Start with [Cost estimator](../../examples/single_agent/ui.py). Its estimator role can only call calculator and has no handoffs. Replace the expression builder with your own input form, register one tool and test allow, deny and timeout paths. The researcher CLI below exercises a different role with search access.

### What you build

A bounded model loop that can call a limited set of tools. The runnable CLI submits a task to the existing researcher agent and reports the result/trajectory. Tool definitions, schemas, policies and platform hard caps live in the platform rather than client input.

### Run the project

```bash
make run
.venv/bin/python -m examples.single_agent.app "Search for the response target and summarize it"
```

For a local knowledge search, index the RAG guide first. Synchronous mode works with the local in-memory queue/defaults; the `--async` option requires a worker and a queue shared across API and worker processes.

### File trace

```text
examples/single_agent/app.py
  → POST /v1/agents/run (routes/agents.py)
  → container.agent_specs() / application/agents_catalog.py
  → application/use_cases/agent_supervisor.py
  → application/tools/registry.py + gate.py + approvals.py
  → budget_guard.py + loop_detector.py
  → model gateway + tool implementation
```

Read [agents route](../../src/genai_platform/adapters/inbound/http/fastapi/routes/agents.py), [agent supervisor](../../src/genai_platform/application/use_cases/agent_supervisor.py), [agent catalog](../../src/genai_platform/application/agents_catalog.py), [tool registry](../../src/genai_platform/application/tools/registry.py), [tool gate](../../src/genai_platform/application/tools/gate.py), [agent/loop settings](../../configs/tools.yaml), and [agent tests](../../tests/unit/test_agent_supervisor.py). For queued runs follow [agent worker](../../workers/agent_worker.py) and [leased runner](../../src/genai_platform/application/jobs/leased_runner.py).

### Tunable options

| Concern | Current seam | Options to choose |
|---|---|---|
| Agent role | `agents` entries in `configs/tools.yaml` | One narrow role, prompt name, allowed tool list, optional handoff targets. |
| Prompt | `configs/prompts.yaml` | Role, task boundaries, tool-selection rules, refusal behavior, expected output contract. Version and evaluate changes. |
| Tools | `application/tools/` plus `configs/tools.yaml` | Minimal allowlist, strict JSON schema, timeout, output cap, per-run call cap. Tool output is untrusted. |
| Permissions | `ToolPolicy` config in `configs/tools.yaml` | Allowed roles/groups/tenants, enabled status, risk, PII handling, approval threshold and approver roles. |
| Budgets | `agent` settings in `configs/base.yaml`; endpoint callers can only tighten | Max steps, tool calls, wall-clock time, cost, max output tokens. Set all caps, not only max steps. |
| Loop controls | `agent` loop settings and `domain/policies/loop_policy.py` | Repeated call threshold, handoff ping-pong limit, stall window/token progress. |
| Execution | `/v1/agents/run` `async_mode` | Sync for short work. Async requires queue, worker, lease/checkpoint, retry, DLQ and idempotency setup. |
| Side effects | Tool policy + approvals | Disabled by default for consequential actions; audit and require approval/four-eyes where appropriate. |
| State | STM/checkpoint/lease adapters | In-memory demo vs shared durable storage for restart/resume/worker operation. Define retention and erase behavior. |

### Build steps

1. Start with one agent and a read-only or reversible tool.
2. Define input/output schemas, tool permissions, side effects, timeouts, idempotency, and result validation.
3. Keep hard caps in platform configuration; caller-provided budgets must never raise those limits.
4. Run unit tests for tool use, denied access, invalid arguments, loop detection, deadlines, cancellation, and provider errors.
5. Add approval, durable checkpoint, queue and worker only if the product needs long-running or consequential actions.
6. Evaluate tool selection and task completion on examples that include unanswerable and adversarial requests.

## 4. Multi-agent application

Start with [Research team](../../examples/multi_agent/ui.py) on the normal API. Index the guide, run the investigator and inspect the trajectory. The investigator can search and transfer to editor. The editor has no tools or outgoing edges. Add a role only when its permissions or responsibility differ. Verify that disallowed handoffs cannot reach privileged tools.

### What you build

A team of role-specialized agents with explicit handoff transitions. In this platform, one active agent executes at a time; the supervisor controls handoff and shares a bounded run budget. The optional CLI demo below uses a scripted local model override to guarantee a researcher → operator transfer without credentials.

### Run the deterministic project

Terminal 1:

```bash
.venv/bin/uvicorn examples.multi_agent.api:create_demo_app --factory --host 127.0.0.1 --port 8001
```

Terminal 2:

```bash
GENAI_API_URL=http://127.0.0.1:8001 .venv/bin/python -m examples.multi_agent.app "Research the request and hand off a summary"
```

The local model script is intentionally fixed and must not be used as a production provider. For real model-selected handoffs, use the standard configured API with a tool-capable provider and account for credentials, nondeterminism, and cost.

### File trace

```text
examples/multi_agent/api.py
  → load local settings + build_container(llm:<default-tier> = ScriptedLLM)
  → FastAPI app factory
examples/multi_agent/app.py
  → POST /v1/agents/run with entry_agent=researcher
  → configs/tools.yaml agent definitions and handoff graph
  → application/agents_catalog.py builds prompts + permitted tools
  → application/use_cases/agent_supervisor.py validates handoff and switches active agent
  → scripted researcher handoff → scripted operator final response
```

Read [multi-agent example server](../../examples/multi_agent/api.py), [multi-agent client](../../examples/multi_agent/app.py), [agent definitions](../../configs/tools.yaml), [role prompts](../../configs/prompts.yaml), [agent catalog](../../src/genai_platform/application/agents_catalog.py), [supervisor](../../src/genai_platform/application/use_cases/agent_supervisor.py), and the [ping-pong test](../../tests/unit/test_agent_supervisor.py). The sample run deliberately avoids side-effecting tools.

### Tunable options

| Concern | Current seam | Options to choose |
|---|---|---|
| Team composition | `agents` in `configs/tools.yaml` | Which roles exist and which jobs truly need multiple roles; each extra turn adds latency/cost. |
| Handoff graph | Each agent's `handoffs` list | Directed, explicit allowed transitions. Avoid cycles unless they have strong stop conditions. |
| Agent responsibilities | `agent.<role>` prompt definitions in `configs/prompts.yaml` | Scope, required evidence, deliverable format, handoff criteria, uncertainty behavior. |
| Tool access | Each agent's `tools` list and tool policy | Role-specific least privilege; a downstream agent must not gain permissions simply because another agent handed off. |
| Handoff data | Supervisor conversation/state | Decide exactly what context transfers; validate and minimize sensitive data. Treat previous-agent output as untrusted. |
| Routing | Shared model gateway/config | Same or different tier per agent (current config shares a run gateway); tune quality/cost and tenant provider policy. |
| Global run budget | Agent platform settings/request | One shared cap across turns: steps, calls, deadline, and spend. Consider per-agent quotas only with deliberate accounting. |
| Loop and failure policy | Loop detector, retry and checkpoint paths | Ping-pong thresholds, repeated actions, cancellation, recovery, resume and terminal-failure behavior. |
| Coordination style | Current supervisor is sequential | Parallel execution is not provided. If required, implement a distinct coordinator, concurrency cap, deterministic aggregation, shared-state strategy, cancellation and partial-failure semantics. |
| Evaluations | `evals/suites/agent_guards.py`, trajectories dataset | Score final quality, correct role selection, handoff necessity, tool safety, number of turns, latency and cost. |

### Build steps

1. Begin with two roles whose responsibilities are genuinely distinct; draw the directed handoff graph first.
2. Make handoff criteria explicit in prompts and restrict possible targets in configuration.
3. Test every allowed transition and invalid transition, plus cycles/ping-pong and max-budget stops.
4. Decide what conversation/context each agent receives and how sensitive data and ACLs are retained across handoffs.
5. Keep tools role-specific; gate side effects and maintain approval, audit, idempotency, and resume semantics.
6. Use scripted turns for deterministic tests; use provider-backed evals only for behavior that requires a real model.
7. Measure the multi-agent design against a single-agent baseline. Remove agents/handoffs that do not improve quality enough to justify added tokens and latency.

## 5. Fixed multi-step application

Start with [Support desk](../../examples/complex_genai/README.md). Choose this pattern when the application decides the next stage. The [workflow route](../../src/genai_platform/adapters/inbound/http/fastapi/routes/workflows.py) owns HTTP validation and timeout. The [application service](../../src/genai_platform/application/use_cases/support.py) decides whether evidence permits drafting and whether the draft is complete enough for review.

1. Define the input and result schemas. Include an explicit state for missing evidence or a truncated stage.
2. Add each stage prompt to configs/prompts.yaml. Pass prior output as untrusted data, record prompt versions and sum token usage.
3. Set a total deadline and limits per stage. For long work, persist transitions with idempotency keys and resume from the last committed stage.
4. Test each branch, including a different user asking the same question and a provider failing between stages. Evaluate drafts and reviewer notes separately.

## Other common application shapes

Not every GenAI product needs a dedicated project type. These are smaller variants you can build by composing the same capabilities.

### Ingestion/indexing service without a RAG answer API

Use this when the product's main task is document import, extraction, indexing, or reindexing and another system consumes the resulting store.

```text
routes/documents.py or routes/ingest.py / CLI load
  → application/use_cases/ingest_pipeline.py
  → parser + guardrails + chunker + embeddings + document/vector/lexical ports
  → selected adapters + outbox event
  → workers/ingest_worker.py for queued jobs/reindex/delete
```

Tune formats, upload/body limits, chunking/index profile, access controls, deduplication, async queue semantics, deletion, and reindex schedule. Read [ingest pipeline](../../src/genai_platform/application/use_cases/ingest_pipeline.py), [ingest routes](../../src/genai_platform/adapters/inbound/http/fastapi/routes/ingest.py), [ingest worker](../../workers/ingest_worker.py), and storage contracts. The RAG example provides an initial document and index workflow.

### Chat with memory

Use this when conversations need bounded history, user preferences, or long-term recall. Memory is optional; do not turn it on without deciding what can be stored, who can recall it, how PII is treated, how users forget it, and how long it persists.

```text
routes/chat.py → application/use_cases/chat_stream.py
  → application/memory/manager.py + working/core/extraction/forgetting services
  → short-term / episodic / long-term / optional graph memory ports
  → selected memory adapters + retention/forgetting worker
```

Tune memory enablement and chat integration, memory kinds, extraction/summarization, token window, TTL/decay, ACL namespace, PII policy, graph association, persistence, and forgetting cadence in `configs/memory.yaml` and related adapter selections. Read [memory documentation](../memory.md), `application/memory/manager.py`, `application/memory/config.py`, and `tests/unit/test_memory.py`.

### Tool-centric workflow without an autonomous agent

Use this when an application knows which operation to perform and wants the platform's tool governance, but does not need a model to repeatedly choose actions. Call the relevant application service directly and keep the operation deterministic. If it is a one-off internal tool action, consider a route/command rather than introducing an agent loop.

```text
route or job handler → application service
  → validated application/tool service + permission checks
  → domain port → adapter
```

Tune schemas, authorization, idempotency, external-call timeout, audit events, approval and retry strategy. For agent-selected tools use the single-agent path instead. Read `application/tools/registry.py`, `gate.py`, `approvals.py`, and the tool implementation/policy. Never use raw `eval` or execute model-generated code.

### Async/event-driven application

Use this when model/document tasks exceed a safe request time or need durable retry/resume. The API acknowledges a job; a separately deployed worker owns execution. This is not equivalent to setting `async_mode=true` with the default in-memory queue across multiple processes.

```text
inbound route → queue/outbox port → shared durable queue
  → worker entry point → leased_runner + lease/checkpoint → application use case
  → ack/retry/DLQ + reconciliation/metrics
```

Tune queue durability and visibility, idempotency key, lease TTL/heartbeat, checkpoint/fencing behavior, retries, DLQ retention/replay, worker concurrency, shutdown grace, and observability. Read [worker traces](feature-traces.md#worker-lifecycle-and-coordination), `domain/ports/queue.py`, `domain/ports/lease.py`, `application/jobs/leased_runner.py`, `workers/_runtime.py`, and worker chaos tests.

### Evaluation-only or model-quality project

Use this when comparing prompts, providers, retrieval profiles, or agent trajectories before exposing a new API. Evals are product behavior evidence, not just CI decoration.

```text
evals/datasets/*.jsonl + configs/evals.yaml
  → evals/harness.py + evals/suites/*
  → evals/metrics.py + versioning.py
  → evals/runners/ci_gate.py → reports/baseline/regression result
```

Tune dataset coverage, sensitive-data/rights handling, deterministic vs judge-based metrics, thresholds, baselines, and version provenance. Read the [eval files map](repository-map.md#evals) and `tests/unit/test_evals.py`. Keep test examples representative and avoid including confidential or unlicensed source material.

## Combine project types without duplicating infrastructure

A product can combine them: for example, an agent can use a RAG-backed search tool, or a chat endpoint can optionally retrieve sources. Prefer this composition:

```text
inbound route / worker → one application use case → domain ports
                                      ├─ model gateway
                                      ├─ retrieval / memory service
                                      └─ governed tools
```

Avoid calling one HTTP route from another internal route. Compose application services through `bootstrap/container.py` or a focused application service; keep inter-service HTTP for actual independently deployed services. Maintain a single source of truth for auth, budgets, model routing, guardrails, and telemetry.

## What every real deployment must decide

Regardless of project type, review:

- Identity, tenant boundaries, authorization and trusted ingress.
- Model/data processor approvals, credentials, region and retention.
- Request and upload limits, timeouts, costs, retries and abuse controls.
- Persistence, migrations, backup/restore, delete/retention, and outage recovery.
- Prompt injection/PII handling for inputs, retrieved context, tools, and outputs.
- Metrics, traces, logs, sensitive-data redaction, alerts, and runbooks.
- Unit, contract, integration, failure-injection, and quality-eval coverage appropriate to the capability.

See [Starting a project from this template](starting-a-project.md) for a project-wide checklist and milestone gates.
