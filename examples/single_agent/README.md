# Single-agent application

## Streamlit

Follow the [workspace instructions](../README.md) and select **Cost estimator**. Edit volumes and token rates, then inspect calculator output and run limits. This role has no handoffs. The CLI below uses the researcher role by default. See [ui.py](ui.py).

## CLI companion

This example runs one bounded agent through `POST /v1/agents/run`. The platform's configured `researcher` agent can search the tenant-visible knowledge base and use its configured low-risk tools.

## Run it

Start the API:

```bash
make install
make run
```

Run the task:

```bash
.venv/bin/python -m examples.single_agent.app "Find the response target in the knowledge base"
```

To demonstrate a knowledge search, first index the RAG sample with `.venv/bin/python -m examples.rag.app "sample question"`. Then run the agent in a second command. The API's deterministic fake model uses the first advertised tool, so its behavior is for wiring demonstration only, not a quality model.

Queued execution is available with `--async` only if an agent worker is running and the configured queue is shared by the API and worker. The default local in-memory queue is not shared across separate processes; use synchronous mode for this local example.

## Files and trace

1. `app.py` validates CLI inputs and calls the agent run endpoint with conservative caller-side budgets.
2. `POST /v1/agents/run` is handled by `src/genai_platform/adapters/inbound/http/fastapi/routes/agents.py`.
3. `container.agent_specs()` resolves configured agent definitions through `src/genai_platform/application/agents_catalog.py` and prompt/tool registries.
4. `src/genai_platform/application/use_cases/agent_supervisor.py` executes the bounded step loop and hands tool calls to `src/genai_platform/application/tools/gate.py`.
5. `src/genai_platform/application/guards/budget_guard.py` and `loop_detector.py` enforce step, tool, cost, deadline, repeated-call, ping-pong, and stall constraints.
6. Agent definitions and handoff edges are in `configs/tools.yaml`; prompts are in `configs/prompts.yaml`; tool policy and platform limits are in those files and `configs/base.yaml`.
7. Async runs continue through `workers/agent_worker.py`, `src/genai_platform/application/jobs/leased_runner.py`, and `workers/_runtime.py`.
8. Tests: `tests/unit/test_agent_supervisor.py`, `tests/unit/test_agent_guards.py`, `tests/unit/test_tools_approvals.py`, and agent-related chaos tests.

## Tunable options

| Option | Current default | Where / implications |
|---|---|---|
| Agent and role prompt | `researcher` | `--entry-agent`; definitions in `configs/tools.yaml`, prompts in `configs/prompts.yaml`. |
| Allowed tools | Researcher tool list | Configure least-privilege tool names per agent in `configs/tools.yaml`; implementation/registration is in `application/tools/` and `application/tools/builtin.py`. |
| Handoffs | Researcher may hand off to operator | The single-agent example chooses the researcher and does not require a handoff. |
| Max steps | 4 requested | `--max-steps`; the endpoint only permits tightening the platform's `agent.max_steps`. |
| Max cost | USD 0.25 requested | `--max-cost-usd`; the endpoint only permits tightening the platform's configured cap. |
| Tool calls/deadline | Platform policy | `agent.max_tool_calls`, `agent.wall_clock_deadline_ms`, repeated-call/stall settings in `configs/base.yaml`. |
| Tool timeout and arguments | Platform/tool policy | Tune timeouts, argument schemas, roles/groups, risk, approval requirements, and per-run limits. |
| Sync/async | synchronous | `--async` queues; production async work needs a distributed/shared queue, worker deployment, retry/DLQ policies, and idempotency. |
| Persistent run state | local adapter selection | Configure leases, checkpoints/memory, queue, audit and approvals for multi-process operation. |

## Build your own single-agent workflow

- Give the agent a narrow role and only the tools needed for that task.
- Define strict tool argument schemas and validate every tool result as untrusted input.
- Make tools idempotent where possible; use approvals and audit for consequential side effects.
- Set platform caps before adding tools; retain the hard ceiling even when callers can request tighter limits.
- Add tests for successful tool use, malformed arguments, denied/approval-required actions, repeated calls, slow tools, provider failures, and cancellation.

See [project-type guidance](../../docs/guidance/project-types.md#3-single-agent-application) for a step-by-step trace.
