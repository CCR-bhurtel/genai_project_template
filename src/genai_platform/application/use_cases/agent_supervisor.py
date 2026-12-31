"""Guarded multi-agent loop.

Every step is bounded by layered stop conditions; the loop can never hang an HTTP/SSE
connection or a worker:

* hard caps (``BudgetGuard``): max_steps, max_tool_calls, wall_clock_deadline_ms, max_cost_usd
* structural loops (``LoopDetector``): repeated ``(tool, canonical_args)``, A->B->A->B
  ping-pong (agent handoffs and actions), and stall (no new tokens / no new state)
* external cancellation (SIGTERM drain, lease loss) via ``cancel_event``

Retryable domain errors (quota, provider outage) checkpoint and propagate so the caller can
retry and resume; terminal errors return ``FAILED``.

Tool governance (optional ``ToolGate``): every proposed call is checked for permission, call
caps, argument schema and guardrails; calls that need human approval park the run as
``AWAITING_APPROVAL`` with the proposal committed to the checkpoint. Resuming re-gates the *same*
pending calls (no new LLM call), executing approved ones and reporting rejections to the model.

The step in flight runs as a task raced against the remaining wall clock and the cancel event.
On any trip, pending tool calls are cancelled, the **last committed** state (never a half-done
step) is checkpointed with a fencing token, and a structured ``PARTIAL_STOPPED`` result with a
``reason_code`` is returned.
"""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import uuid
from collections import Counter
from collections.abc import Awaitable, Callable, Coroutine, Mapping
from dataclasses import dataclass, field
from typing import Any, Literal

from genai_platform.application.guards.budget_guard import BudgetGuard
from genai_platform.application.guards.loop_detector import LoopDetector
from genai_platform.application.reconciliation.settle_usage import UsageMeter
from genai_platform.application.resilience.llm_gateway import LLMGateway, RoutedLLM
from genai_platform.application.security.guardrails import GuardrailService
from genai_platform.application.tenancy import TenantDirectory
from genai_platform.application.tools.gate import GateDecision, ToolGate
from genai_platform.application.use_cases.chat_stream import estimate_prompt_tokens
from genai_platform.domain.errors import DomainError, StaleFencingToken
from genai_platform.domain.models.budgets import (
    AgentCheckpoint,
    AgentRunResult,
    LoopSignature,
    RunBudget,
    RunStatus,
    StopReason,
)
from genai_platform.domain.models.messages import LLMRequest, LLMResult, Message, TokenUsage, ToolCall, ToolSpec
from genai_platform.domain.models.security import GuardAction, GuardContext, GuardStage
from genai_platform.domain.models.tenancy import Principal
from genai_platform.domain.policies.loop_policy import LoopPolicy, escalation_for
from genai_platform.domain.ports.clock import Clock
from genai_platform.domain.ports.memory import ShortTermMemoryPort
from genai_platform.domain.ports.telemetry import GenAI, MetricsPort, TracerPort

ToolFn = Callable[[dict[str, Any]], Awaitable[str]]
HANDOFF_TOOL = "handoff"


@dataclass(frozen=True)
class AgentSpec:
    name: str
    system_prompt: str
    tools: Mapping[str, ToolFn] = field(default_factory=dict)
    tool_specs: tuple[ToolSpec, ...] = ()
    handoffs: tuple[str, ...] = ()

    def advertised_tools(self) -> tuple[ToolSpec, ...]:
        if not self.handoffs:
            return self.tool_specs
        handoff = ToolSpec(
            name=HANDOFF_TOOL,
            description=f"Transfer control to another agent: {', '.join(self.handoffs)}",
            parameters={
                "type": "object",
                "properties": {"agent": {"type": "string", "enum": list(self.handoffs)}},
                "required": ["agent"],
            },
        )
        return (*self.tool_specs, handoff)


@dataclass(frozen=True)
class AgentConfig:
    max_output_tokens: int = 512
    tool_timeout_seconds: float = 20.0
    model_tier: str | None = None
    max_tool_output_chars: int = 8_000


@dataclass
class _RunState:
    run_id: str
    active: str
    messages: list[Message]
    usage: TokenUsage = field(default_factory=TokenUsage)
    trajectory: list[str] = field(default_factory=list)
    tool_counts: Counter[str] = field(default_factory=Counter)
    approval_context: dict[str, Any] = field(default_factory=dict)
    prompt_refs: tuple[str, ...] = ()


@dataclass(frozen=True)
class _StepOutcome:
    kind: Literal["continue", "final", "stop", "awaiting"]
    text: str = ""
    reason: StopReason | None = None
    detail: str = ""
    approvals: tuple[str, ...] = ()


class AgentSupervisor:
    def __init__(
        self,
        *,
        gateway: LLMGateway,
        meter: UsageMeter,
        memory: ShortTermMemoryPort,
        tenants: TenantDirectory,
        policy: LoopPolicy,
        clock: Clock,
        tracer: TracerPort,
        metrics: MetricsPort,
        config: AgentConfig | None = None,
        tool_gate: ToolGate | None = None,
        guardrails: GuardrailService | None = None,
    ) -> None:
        self.tool_gate = tool_gate
        self._guardrails = guardrails
        self._gateway = gateway
        self._meter = meter
        self._memory = memory
        self._tenants = tenants
        self.policy = policy
        self._clock = clock
        self._tracer = tracer
        self._metrics = metrics
        self.config = config or AgentConfig()

    async def run(
        self,
        principal: Principal,
        *,
        agents: Mapping[str, AgentSpec],
        entry_agent: str,
        task: str,
        run_id: str | None = None,
        fencing_token: int | None = None,
        cancel_event: asyncio.Event | None = None,
        resume: bool = False,
        budget: RunBudget | None = None,
        approval_context: dict[str, Any] | None = None,
        prompt_refs: tuple[str, ...] = (),
    ) -> AgentRunResult:
        run_id = run_id or uuid.uuid4().hex
        policy = self.policy if budget is None else self.policy.model_copy(update={"budget": budget})
        guard = BudgetGuard(policy.budget, clock=self._clock)
        detector = LoopDetector(policy)
        cancel = cancel_event or asyncio.Event()
        tenant = self._tenants.get(principal.tenant_id)
        llm = self._gateway.resolve(
            requested_tier=self.config.model_tier,
            tenant_tier=tenant.tier,
            routing_key=run_id,
            allowed_providers=tenant.allowed_providers,
        )
        state = _RunState(
            run_id=run_id,
            active=entry_agent,
            messages=[
                Message(role="system", content=agents[entry_agent].system_prompt),
                Message(role="user", content=task),
            ],
        )
        restored = False
        if resume:
            cp = await self._memory.load_checkpoint(run_id)
            if cp is not None:
                restored = True
                state = _RunState(run_id=run_id, active=cp.active_agent, messages=list(cp.messages), usage=cp.usage)
                state.tool_counts = Counter(cp.tool_counts)
                guard.restore(steps=cp.step, tool_calls=cp.tool_calls_made, cost_usd=cp.cost_usd)
        state.approval_context = approval_context or {}
        state.prompt_refs = prompt_refs
        if not restored and self._guardrails is not None:
            checked = await self._guardrails.check(
                GuardStage.INPUT,
                task,
                GuardContext(tenant_id=principal.tenant_id, user_id=principal.user_id, stage=GuardStage.INPUT),
            )
            GuardrailService.enforce(checked)  # raises before any spend
            state.messages[1] = Message(role="user", content=checked.text)

        with self._tracer.span(
            "agent.run",
            {GenAI.OPERATION_NAME: "invoke_agent", GenAI.AGENT_NAME: entry_agent, GenAI.TENANT_ID: principal.tenant_id},
        ) as span:
            while True:
                if cancel.is_set():
                    return await self._stop(principal, state, guard, StopReason.CANCELLED, "", fencing_token)
                reason = guard.check_before_step()
                if reason is not None:
                    return await self._stop(principal, state, guard, reason, "", fencing_token)
                try:
                    outcome = await self._bounded(
                        self._step(principal, llm, agents, state, guard, detector, fencing_token),
                        timeout=guard.remaining_seconds(),
                        cancel=cancel,
                    )
                except StaleFencingToken as exc:
                    return self._result(state, guard, RunStatus.FAILED, StopReason.LEASE_LOST, str(exc), False)
                except DomainError as exc:
                    span.record_exception(exc)
                    saved = await self._checkpoint(principal, state, guard, fencing_token)
                    if exc.retryable:
                        # Transient (quota, provider outage): the checkpoint is saved, so let the
                        # caller retry/resume (worker: nack + backoff; HTTP: 429/503 + Retry-After).
                        raise
                    return self._result(state, guard, RunStatus.FAILED, None, f"{exc.code}: {exc}", saved)
                if outcome == "timeout":
                    return await self._stop(principal, state, guard, StopReason.WALL_CLOCK_DEADLINE, "", fencing_token)
                if outcome == "cancelled":
                    return await self._stop(principal, state, guard, StopReason.CANCELLED, "", fencing_token)
                assert isinstance(outcome, _StepOutcome)
                if outcome.kind == "awaiting":
                    self._metrics.increment("agent.awaiting_approval")
                    return self._result(
                        state,
                        guard,
                        RunStatus.AWAITING_APPROVAL,
                        StopReason.AWAITING_APPROVAL,
                        "tool call(s) need human approval",
                        True,
                        pending=outcome.approvals,
                    )
                if outcome.kind == "final":
                    span.set_attribute(GenAI.COST_USD, guard.cost_usd)
                    text = outcome.text
                    if self._guardrails is not None:
                        checked = await self._guardrails.check(
                            GuardStage.OUTPUT,
                            text,
                            GuardContext(
                                tenant_id=principal.tenant_id, user_id=principal.user_id, stage=GuardStage.OUTPUT
                            ),
                        )
                        if checked.blocked:
                            saved = await self._checkpoint(principal, state, guard, fencing_token)
                            return self._result(
                                state,
                                guard,
                                RunStatus.FAILED,
                                StopReason.GUARDRAIL,
                                "output blocked: " + ",".join(checked.categories),
                                saved,
                                output="",
                            )
                        if checked.action is GuardAction.REDACT:
                            text = checked.text
                    saved = await self._checkpoint(principal, state, guard, fencing_token)
                    self._metrics.increment("agent.completed")
                    return self._result(state, guard, RunStatus.COMPLETED, None, "", saved, output=text)
                if outcome.kind == "stop":
                    assert outcome.reason is not None
                    span.set_attribute(GenAI.STOP_REASON, outcome.reason.value)
                    return await self._stop(principal, state, guard, outcome.reason, outcome.detail, fencing_token)

    # -- step ---------------------------------------------------------------------------------

    async def _bounded(
        self,
        coro: Coroutine[Any, Any, _StepOutcome],
        *,
        timeout: float,  # noqa: ASYNC109 - raced against cancel, not a plain wait_for
        cancel: asyncio.Event,
    ) -> _StepOutcome | Literal["timeout", "cancelled"]:
        step = asyncio.ensure_future(coro)
        waiter = asyncio.ensure_future(cancel.wait())
        try:
            done, _ = await asyncio.wait({step, waiter}, timeout=timeout, return_when=asyncio.FIRST_COMPLETED)
        except asyncio.CancelledError:
            step.cancel()
            raise
        finally:
            waiter.cancel()
        if step in done:
            return step.result()
        step.cancel()  # cancels the LLM call and every pending tool task (TaskGroup)
        with contextlib.suppress(asyncio.CancelledError, Exception):
            await step
        return "cancelled" if cancel.is_set() else "timeout"

    async def _call_llm(
        self, principal: Principal, llm: RoutedLLM, request: LLMRequest, run_id: str, fencing_token: int | None
    ) -> tuple[LLMResult, float]:
        profile = llm.primary
        prompt_tokens = estimate_prompt_tokens(llm, request.messages)
        reservation = await self._meter.reserve(
            principal,
            limiter_key=f"{profile.target.provider}:{profile.target.model}",
            estimated_tokens=prompt_tokens + request.max_output_tokens,
            job_id=run_id,
        )
        try:
            result = await llm.complete(request)
        except asyncio.CancelledError:
            # The provider already billed the prompt; record it as a partial settlement.
            await asyncio.shield(
                self._meter.settle(
                    reservation,
                    usage=TokenUsage(input_tokens=prompt_tokens),
                    provider=profile.target.provider,
                    model=profile.target.model,
                    pricing=profile.pricing,
                    fencing_token=fencing_token,
                    partial=True,
                )
            )
            raise
        except BaseException:
            await asyncio.shield(self._meter.release(reservation))
            raise
        served = llm.served or profile
        entry = await asyncio.shield(
            self._meter.settle(
                reservation,
                usage=result.usage,
                provider=served.target.provider,
                model=served.target.model,
                pricing=served.pricing,
                fencing_token=fencing_token,
            )
        )
        return result, (entry.cost_usd if entry else served.pricing.cost(result.usage))

    async def _run_tool(
        self, principal: Principal, agent: AgentSpec, call: ToolCall, arguments: dict[str, Any] | None = None
    ) -> str:
        fn = agent.tools.get(call.name)
        if fn is None:
            return f"ERROR: unknown tool {call.name!r}"
        timeout = self.config.tool_timeout_seconds
        if self.tool_gate is not None:
            timeout = self.tool_gate.registry.policy(call.name).timeout_seconds or timeout
        try:
            async with asyncio.timeout(timeout):
                out = await fn(dict(arguments if arguments is not None else call.arguments))
        except TimeoutError:
            return f"ERROR: tool {call.name} timed out after {timeout}s"
        except DomainError as exc:
            return f"ERROR: {exc.code}: {exc}"
        out = out[: self.config.max_tool_output_chars]
        if self.tool_gate is not None:
            out = await self.tool_gate.screen_result(principal, call, out)
        return out

    async def _step(
        self,
        principal: Principal,
        llm: RoutedLLM,
        agents: Mapping[str, AgentSpec],
        state: _RunState,
        guard: BudgetGuard,
        detector: LoopDetector,
        fencing_token: int | None,
    ) -> _StepOutcome:
        agent = agents[state.active]
        last = state.messages[-1] if len(state.messages) > 2 else None
        if last is not None and last.role == "assistant" and last.tool_calls:
            # Resuming a step parked for approval: re-gate the committed proposal, no LLM call.
            messages = [Message(role="system", content=agent.system_prompt), *state.messages[1:-1]]
            assistant = last
            result = LLMResult(text=last.content, usage=TokenUsage(), model="", provider="", tool_calls=last.tool_calls)
        else:
            messages = [Message(role="system", content=agent.system_prompt), *state.messages[1:]]
            request = LLMRequest(
                messages=tuple(messages),
                model=llm.primary.target.model,
                temperature=0.0,
                max_output_tokens=self.config.max_output_tokens,
                tools=agent.advertised_tools(),
            )
            result, cost = await self._call_llm(principal, llm, request, state.run_id, fencing_token)
            guard.record_step()
            guard.add_cost(cost)
            state.usage = state.usage + result.usage
            assistant = Message(role="assistant", content=result.text, tool_calls=result.tool_calls)

        if not result.tool_calls:
            state.messages = [*messages, assistant]
            state.trajectory.append(f"{agent.name}:final")
            return _StepOutcome(kind="final", text=result.text)

        if (reason := guard.check_tool_calls(len(result.tool_calls))) is not None:
            return _StepOutcome(kind="stop", reason=reason)
        if len({call.id for call in result.tool_calls}) != len(result.tool_calls):
            return _StepOutcome(kind="stop", reason=StopReason.GUARDRAIL, detail="duplicate tool call identifiers")
        next_agent = state.active
        for call in result.tool_calls:
            state.trajectory.append(f"{agent.name}:{call.name}")
            if call.name == HANDOFF_TOOL:
                target = str(call.arguments.get("agent", ""))
                if target not in agent.handoffs or target not in agents:
                    continue  # reported back to the model as a tool error below
                if (reason := detector.observe_handoff(target)) is not None:
                    return _StepOutcome(kind="stop", reason=reason, detail=detector.last_trip)
                next_agent = target
            elif (
                reason := detector.observe_action(LoopSignature.of(call.name, call.arguments, actor=agent.name))
            ) is not None:
                return _StepOutcome(kind="stop", reason=reason, detail=detector.last_trip)

        decisions: dict[str, GateDecision] = {}
        if self.tool_gate is not None:
            pending: list[str] = []
            proposed = state.tool_counts.copy()
            for call in result.tool_calls:
                if call.name == HANDOFF_TOOL:
                    continue
                if call.name not in agent.tools:
                    decisions[call.id] = GateDecision(kind="deny", message="ERROR: tool unavailable to this agent")
                    continue
                decision = await self.tool_gate.authorize(
                    principal,
                    run_id=state.run_id,
                    call=call,
                    calls_so_far=proposed,
                    context=state.approval_context,
                )
                decisions[call.id] = decision
                if decision.kind in ("allow", "pending"):
                    proposed[call.name] += 1
                if decision.kind == "pending" and decision.approval_id:
                    pending.append(decision.approval_id)
            if pending:
                # Commit the proposal (not its results) so a resume re-gates exactly these calls.
                state.messages = [*messages, assistant]
                await self._checkpoint(principal, state, guard, fencing_token, raise_stale=True)
                return _StepOutcome(kind="awaiting", approvals=tuple(pending))

        async with asyncio.TaskGroup() as tg:  # cancellation of the step cancels every tool
            tasks = {
                call.id: tg.create_task(
                    self._run_tool(
                        principal, agent, call, decisions[call.id].arguments if call.id in decisions else None
                    )
                )
                for call in result.tool_calls
                if call.name != HANDOFF_TOOL and (call.id not in decisions or decisions[call.id].kind == "allow")
            }
        tool_msgs: list[Message] = []
        for call in result.tool_calls:
            if call.name == HANDOFF_TOOL:
                target = str(call.arguments.get("agent", ""))
                content = f"handed off to {target}" if target == next_agent else f"ERROR: cannot hand off to {target!r}"
            elif call.id in tasks:
                content = tasks[call.id].result()
                state.tool_counts[call.name] += 1
            else:
                content = decisions[call.id].message
            tool_msgs.append(Message(role="tool", content=content, name=call.name, tool_call_id=call.id))
        guard.record_tool_calls(len(result.tool_calls))

        state_hash = hashlib.sha256(
            (next_agent + "\x1f" + "\x1f".join(m.content for m in tool_msgs)).encode()
        ).hexdigest()
        # Commit: the step completed, so this is now the last valid state.
        state.messages = [*messages, assistant, *tool_msgs]
        state.active = next_agent
        await self._checkpoint(principal, state, guard, fencing_token, raise_stale=True)
        if (
            reason := detector.observe_step(output_tokens=result.usage.output_tokens, state_hash=state_hash)
        ) is not None:
            return _StepOutcome(kind="stop", reason=reason, detail=detector.last_trip)
        return _StepOutcome(kind="continue")

    # -- termination ----------------------------------------------------------------------------

    async def _checkpoint(
        self,
        principal: Principal,
        state: _RunState,
        guard: BudgetGuard,
        fencing_token: int | None,
        *,
        raise_stale: bool = False,
    ) -> bool:
        cp = AgentCheckpoint(
            run_id=state.run_id,
            tenant_id=principal.tenant_id,
            step=guard.steps,
            active_agent=state.active,
            messages=tuple(state.messages),
            tool_counts=dict(state.tool_counts),
            tool_calls_made=guard.tool_calls,
            cost_usd=guard.cost_usd,
            usage=state.usage,
            created_at=self._clock.now(),
        )
        try:
            await self._memory.save_checkpoint(cp, fencing_token=fencing_token or 0)
        except StaleFencingToken:
            self._metrics.increment("agent.stale_fence_blocked")
            if raise_stale:
                raise
            return False
        return True

    async def _stop(
        self,
        principal: Principal,
        state: _RunState,
        guard: BudgetGuard,
        reason: StopReason,
        detail: str,
        fencing_token: int | None,
    ) -> AgentRunResult:
        saved = await self._checkpoint(principal, state, guard, fencing_token)
        self._metrics.increment("agent.partial_stop", tags={"reason": reason.value})
        detail = detail or reason.value
        detail = f"{detail}; escalation={escalation_for(reason).value}"
        status = RunStatus.PARTIAL_STOPPED if saved else RunStatus.FAILED
        return self._result(state, guard, status, reason if saved else StopReason.LEASE_LOST, detail, saved)

    def _result(
        self,
        state: _RunState,
        guard: BudgetGuard,
        status: RunStatus,
        reason: StopReason | None,
        detail: str,
        saved: bool,
        *,
        output: str | None = None,
        pending: tuple[str, ...] = (),
    ) -> AgentRunResult:
        return AgentRunResult(
            run_id=state.run_id,
            status=status,
            output=output or "",  # Only final, screened text may leave the supervisor.
            steps=guard.steps,
            tool_calls=guard.tool_calls,
            cost_usd=round(guard.cost_usd, 8),
            usage=state.usage,
            reason_code=reason,
            detail=detail,
            checkpoint_saved=saved,
            trajectory=tuple(state.trajectory),
            pending_approvals=pending,
            prompt_refs=state.prompt_refs,
        )
