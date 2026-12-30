"""Every tool call an agent proposes passes this gate before it runs, and every result passes it
before the model sees it.

Order of checks (cheapest, most decisive first): permission -> per-run call cap -> argument schema
-> TOOL_ARGS guardrails (PII / exfiltration / injection in arguments) -> human approval. Results:
TOOL_RESULT guardrails (indirect injection, secrets, PII) -> spotlighting.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Literal

from genai_platform.application.security.guardrails import GuardrailService
from genai_platform.application.security.spotlight import wrap_untrusted
from genai_platform.application.tools.approvals import ApprovalService
from genai_platform.application.tools.registry import ToolRegistry
from genai_platform.domain.models.messages import ToolCall
from genai_platform.domain.models.security import GuardAction, GuardContext, GuardStage
from genai_platform.domain.models.tenancy import Principal
from genai_platform.domain.models.tools import ApprovalStatus
from genai_platform.domain.policies.json_schema import validate
from genai_platform.domain.ports.telemetry import MetricsPort


@dataclass(frozen=True)
class GateDecision:
    kind: Literal["allow", "deny", "pending"]
    message: str = ""
    approval_id: str | None = None
    arguments: dict[str, Any] = field(default_factory=dict)


class ToolGate:
    def __init__(
        self,
        *,
        registry: ToolRegistry,
        metrics: MetricsPort,
        approvals: ApprovalService | None = None,
        guardrails: GuardrailService | None = None,
        spotlight_results: bool = True,
    ) -> None:
        self.registry = registry
        self._approvals = approvals
        self._guardrails = guardrails
        self._metrics = metrics
        self._spotlight = spotlight_results

    def _deny(self, call: ToolCall, reason: str, message: str) -> GateDecision:
        self._metrics.increment("tools.denied", tags={"tool": call.name, "reason": reason})
        return GateDecision(kind="deny", message=f"ERROR: {message}")

    async def authorize(
        self,
        principal: Principal,
        *,
        run_id: str,
        call: ToolCall,
        calls_so_far: Counter[str],
        context: dict[str, Any],
    ) -> GateDecision:
        policy = self.registry.policy(call.name)
        if not policy.permits(principal):
            return self._deny(call, "permission", f"permission denied for tool {call.name!r}")
        if policy.max_calls_per_run is not None and calls_so_far[call.name] >= policy.max_calls_per_run:
            return self._deny(call, "max_calls", f"tool {call.name!r} call limit reached for this run")
        definition = self.registry.definition(call.name)
        if definition is not None:
            errors = validate(dict(call.arguments), definition.parameters)
            if errors:
                return self._deny(call, "schema", "invalid arguments: " + "; ".join(errors[:5]))
        args = dict(call.arguments)
        display = dict(args)
        if self._guardrails is not None:
            for key, value in args.items():
                if not isinstance(value, str):
                    continue
                ctx = GuardContext(
                    tenant_id=principal.tenant_id, user_id=principal.user_id, stage=GuardStage.TOOL_ARGS, tool=call.name
                )
                result = await self._guardrails.check(GuardStage.TOOL_ARGS, value, ctx)
                if result.blocked:
                    return self._deny(
                        call, "guardrail", f"arguments blocked by security policy ({', '.join(result.categories)})"
                    )
                if result.text != value:
                    pii = any(f.family == "pii" for f in result.findings)
                    if pii and policy.pii_in_args == "block":
                        return self._deny(call, "pii", "arguments contain personal data")
                    display[key] = result.text
                    if pii and policy.pii_in_args == "redact":
                        args[key] = result.text
        if policy.needs_approval():
            if self._approvals is None:
                return self._deny(call, "approval", f"tool {call.name!r} requires approval but approvals are disabled")
            existing = await self._approvals.status_for(principal.tenant_id, run_id, call.id, args)
            if existing is None or existing.status is ApprovalStatus.PENDING:
                req = existing or await self._approvals.ensure_request(
                    principal,
                    run_id=run_id,
                    tool_call_id=call.id,
                    tool=call.name,
                    arguments=args,
                    display_arguments=display,
                    context=context,
                )
                return GateDecision(kind="pending", approval_id=req.approval_id, arguments=args)
            if existing.status is not ApprovalStatus.APPROVED:
                return self._deny(
                    call,
                    "approval",
                    f"call {existing.status.value} by approver" + (f": {existing.reason}" if existing.reason else ""),
                )
        return GateDecision(kind="allow", arguments=args)

    async def screen_result(self, principal: Principal, call: ToolCall, output: str) -> str:
        if self._guardrails is not None:
            ctx = GuardContext(
                tenant_id=principal.tenant_id, user_id=principal.user_id, stage=GuardStage.TOOL_RESULT, tool=call.name
            )
            result = await self._guardrails.check(GuardStage.TOOL_RESULT, output, ctx)
            if result.blocked:
                self._metrics.increment("tools.result_withheld", tags={"tool": call.name})
                return f"ERROR: result of {call.name} withheld by security policy ({', '.join(result.categories)})"
            if result.action is GuardAction.REDACT:
                output = result.text
        return wrap_untrusted(output, source=f"tool:{call.name}") if self._spotlight else output
