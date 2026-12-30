"""Tool permission policy and the human-approval lifecycle (four-eyes, expiry, exact-argument binding)."""

from __future__ import annotations

import pytest

from genai_platform.adapters.outbound.approvals.memory import InMemoryApprovalStore
from genai_platform.adapters.outbound.queue.memory import InMemoryOutbox, InMemoryQueue
from genai_platform.adapters.outbound.telemetry.memory import RecordingAuditLog, RecordingMetrics
from genai_platform.application.tools.approvals import ApprovalService
from genai_platform.domain.errors import AccessDenied, Conflict
from genai_platform.domain.models.budgets import LoopSignature
from genai_platform.domain.models.tenancy import Principal
from genai_platform.domain.models.tools import ApprovalStatus, ToolPolicy, ToolRisk, arguments_hash
from genai_platform.testing import ManualClock

DELETE = ToolPolicy(
    name="delete_customer",
    risk=ToolRisk.CRITICAL,
    side_effects=True,
    allowed_roles=frozenset({"support-lead"}),
    requires_approval=True,
    approver_roles=frozenset({"data-protection"}),
    approval_ttl_seconds=900,
    max_calls_per_run=1,
)


def who(user: str, *roles: str, tenant: str = "acme", groups: tuple[str, ...] = ()) -> Principal:
    return Principal(tenant_id=tenant, user_id=user, roles=frozenset(roles), groups=frozenset(groups))


# --- arguments_hash: exact binding -----------------------------------------------------------


def test_arguments_hash_is_case_and_whitespace_exact() -> None:
    assert arguments_hash({"customer_id": "cus_8F2a"}) != arguments_hash({"customer_id": "cus_8f2a"})
    assert arguments_hash({"note": "pay 100"}) != arguments_hash({"note": "pay   100"})


def test_arguments_hash_ignores_key_order() -> None:
    assert arguments_hash({"a": 1, "b": {"y": 2, "x": 3}}) == arguments_hash({"b": {"x": 3, "y": 2}, "a": 1})


def test_loop_signature_still_normalizes() -> None:
    """Loop detection deliberately folds case/whitespace; the approval fix must not change that."""
    assert (
        LoopSignature.of("search", {"q": "Refund  POLICY"}).digest
        == LoopSignature.of("search", {"q": "refund policy"}).digest
    )


# --- ToolPolicy ------------------------------------------------------------------------------


def test_permits_requires_every_axis() -> None:
    policy = ToolPolicy(
        name="t",
        allowed_tenants=frozenset({"acme"}),
        allowed_roles=frozenset({"ops"}),
        allowed_groups=frozenset({"eu"}),
    )
    assert policy.permits(who("a", "ops", groups=("eu",)))
    assert not policy.permits(who("a", "ops", groups=("eu",), tenant="globex"))  # role match never beats tenant
    assert not policy.permits(who("a", groups=("eu",)))
    assert not policy.permits(who("a", "ops"))
    assert not ToolPolicy(name="t", enabled=False).permits(who("a"))
    assert ToolPolicy(name="open").permits(who("anyone"))  # empty restriction = unrestricted


def test_needs_approval_by_flag_or_risk_threshold() -> None:
    assert DELETE.needs_approval()
    assert ToolPolicy(name="t", risk=ToolRisk.HIGH, approval_min_risk=ToolRisk.HIGH).needs_approval()
    assert not ToolPolicy(name="t", risk=ToolRisk.MEDIUM, approval_min_risk=ToolRisk.HIGH).needs_approval()
    assert not ToolPolicy(name="t").needs_approval()


def test_may_approve_enforces_roles_and_four_eyes() -> None:
    assert DELETE.may_approve(who("dpo", "data-protection"), requested_by="sam")
    assert not DELETE.may_approve(who("sam", "data-protection"), requested_by="sam")  # four-eyes
    assert not DELETE.may_approve(who("lee", "support-lead"), requested_by="sam")  # can call, can't approve
    relaxed = DELETE.model_copy(update={"four_eyes": False})
    assert relaxed.may_approve(who("sam", "data-protection"), requested_by="sam")


# --- ApprovalService lifecycle ---------------------------------------------------------------


@pytest.fixture
def clock() -> ManualClock:
    return ManualClock()


@pytest.fixture
def service(clock: ManualClock) -> ApprovalService:
    return ApprovalService(
        store=InMemoryApprovalStore(),
        policies=lambda name: DELETE,
        clock=clock,
        outbox=InMemoryOutbox(),
        queue=InMemoryQueue(clock=clock),
        audit=RecordingAuditLog(),
        metrics=RecordingMetrics(),
    )


ARGS = {"customer_id": "cus_8F2a"}


async def request(service: ApprovalService, args: dict[str, str] = ARGS) -> str:
    req = await service.ensure_request(
        who("sam", "support-lead"),
        run_id="run-1",
        tool_call_id="call-1",
        tool="delete_customer",
        arguments=args,
        display_arguments=args,
        context={},
    )
    return req.approval_id


async def test_ensure_request_is_idempotent(service: ApprovalService) -> None:
    first = await request(service)
    assert await request(service) == first
    assert len(await service.list_pending(who("dpo", "data-protection"))) == 1


async def test_requester_cannot_approve_own_call(service: ApprovalService) -> None:
    approval_id = await request(service)
    with pytest.raises(AccessDenied):
        await service.decide(who("sam", "support-lead", "data-protection"), approval_id, approve=True)


async def test_approved_call_runs_only_with_exact_arguments(service: ApprovalService) -> None:
    approval_id = await request(service)
    decided = await service.decide(who("dpo", "data-protection"), approval_id, approve=True)
    assert decided.status is ApprovalStatus.APPROVED

    ok = await service.status_for("acme", "run-1", "call-1", {"customer_id": "cus_8F2a"})
    assert ok is not None and ok.status is ApprovalStatus.APPROVED
    with pytest.raises(Conflict):  # a different customer, differing only in case
        await service.status_for("acme", "run-1", "call-1", {"customer_id": "cus_8f2a"})


async def test_decision_is_final(service: ApprovalService) -> None:
    approval_id = await request(service)
    await service.decide(who("dpo", "data-protection"), approval_id, approve=False, reason="wrong customer")
    with pytest.raises(Conflict):
        await service.decide(who("dpo2", "data-protection"), approval_id, approve=True)


async def test_stale_approval_expires(service: ApprovalService, clock: ManualClock) -> None:
    approval_id = await request(service)
    clock.advance(DELETE.approval_ttl_seconds + 1)
    with pytest.raises(Conflict):
        await service.decide(who("dpo", "data-protection"), approval_id, approve=True)
    req = await service.status_for("acme", "run-1", "call-1", ARGS)
    assert req is not None and req.status is ApprovalStatus.EXPIRED
