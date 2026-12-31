# Multi-agent application

## Streamlit

Follow the [workspace instructions](../README.md) and select **Research team**. Index the guide and run an investigator → editor handoff on the normal API. The investigator searches with your ACL. The editor cannot call tools. The separate CLI demo below exercises a scripted handoff. See [ui.py](ui.py).

## CLI companion

This example reuses the platform's configured `researcher` and `operator` agents. To make the handoff observable without a vendor API key, it provides a local-only API factory that injects a scripted LLM. The script asks the researcher to hand off to the operator; the operator returns a fixed demo completion.

This demonstrates **sequential handoff**, not parallel agents or independent concurrent planning. The platform's supervisor runs one active agent at a time.

## Run the deterministic local demo

From the repository root, start the example API on a separate local port:

```bash
make install
.venv/bin/uvicorn examples.multi_agent.api:create_demo_app --factory --host 127.0.0.1 --port 8001
```

In another terminal, call it:

```bash
GENAI_API_URL=http://127.0.0.1:8001 .venv/bin/python -m examples.multi_agent.app "Review the request and hand off a summary"
```

Expected trajectory contains `researcher:handoff` followed by `operator:final`. The injected script is deterministic demo code, not a real model. It purposely does not call side-effecting tools. Keep this server on localhost.

To try model-selected handoffs instead, run the standard API with a tool-capable configured model and use `configs/tools.yaml`; expect non-deterministic provider decisions and associated cost. Disable or approval-gate side-effecting tools in your environment.

## Files and trace

1. `api.py` builds a configured platform API and overrides only the default model tier with `ScriptedLLM` to force a deterministic handoff.
2. `app.py` calls the same `/v1/agents/run` API as the single-agent project and prints the supervisor trajectory.
3. `configs/tools.yaml` defines `researcher` and `operator`, their prompt references, allowed tools, and allowed handoff targets.
4. `configs/prompts.yaml` supplies the two role prompts. `src/genai_platform/application/agents_catalog.py` renders those prompts and binds per-agent tools.
5. `src/genai_platform/application/use_cases/agent_supervisor.py` advertises a handoff tool, validates that the target is allowed, changes the active agent, and records the trajectory.
6. `src/genai_platform/testing/scripted_llm.py` provides deterministic LLM turns. The pattern is also exercised in `tests/unit/test_agent_supervisor.py`.
7. Review [single-agent guidance](../single_agent/README.md) for shared budgets, tool gates, approvals, and queue behavior.

## Tunable design options

| Option | Current demo | Production design considerations |
|---|---|---|
| Agent set | `researcher`, `operator` | Define narrow responsibilities and avoid redundant agents that amplify tokens without improving quality. |
| Handoff graph | Researcher → operator is allowed; config also allows reverse handoff | Keep handoff edges explicit and minimal; add tests preventing unauthorized targets and ping-pong. |
| Handoff selection | Scripted, deterministic | Replace the example override with a tool-capable LLM only after provider, prompt, routing, and spend policy are configured. |
| Prompts | `agent.researcher`, `agent.operator` | Version and evaluate prompts; describe each role, output contract, and when to hand off. |
| Tools | Configured per agent | Minimize each agent's tool set. Tool policies govern permissions, schemas, call limits, risk, approval, and timeouts. |
| Execution | Sequential supervisor loop | This platform does not provide parallel multi-agent execution. A parallel orchestrator needs explicit concurrency, shared-state conflict, cancellation, budget accounting, and merge policies. |
| Run budget | Caller requests at most 4 steps in the example | Platform settings are the hard cap. Tune steps, tool calls, deadline, and cost together. |
| Approvals | Side effects are not exercised | Keep sensitive tools disabled by default; require human review, audit, idempotency, and a resume path. |

## Extending to a real multi-agent product

1. Sketch the agent graph and define each agent's purpose, permitted tools, outputs, and handoff conditions.
2. Add agent definitions and prompts; keep only valid handoff edges.
3. Replace scripted responses with a tool-capable provider and test handoff decisions, malformed tool calls, and final-output contracts.
4. Add application-level result validation between agents; never treat one agent's output as trusted authorization or executable instruction.
5. Add role-specific tools and policies, budgets, approval gates, audit events, and tenant ACL tests.
6. Evaluate whole trajectories (quality, number of handoffs, tool accuracy, latency, and cost), not just final answers.
7. If parallel work is required, design it explicitly rather than assuming handoffs execute concurrently.
