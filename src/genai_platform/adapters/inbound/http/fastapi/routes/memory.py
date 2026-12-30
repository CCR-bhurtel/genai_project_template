"""User-controlled memory: see, search, add, correct and delete what the assistant remembers."""

from __future__ import annotations

from typing import Any, Literal

from fastapi import APIRouter
from pydantic import BaseModel, Field

from genai_platform.adapters.inbound.http.fastapi.dependencies import AdminDep, ContainerDep, PrincipalDep
from genai_platform.application.memory.core import MemoryRejected
from genai_platform.domain.errors import GuardrailBlocked
from genai_platform.domain.models.memory import MemoryItem, MemoryKind, MemorySource, UserProfile, user_namespace

router = APIRouter(prefix="/v1/memory", tags=["memory"])


def _view(item: MemoryItem) -> dict[str, Any]:
    return item.model_dump(mode="json", exclude={"embedding"})


class SaveBody(BaseModel):
    kind: Literal["semantic", "episodic", "procedural"] = "semantic"
    content: str = Field(min_length=1, max_length=4_000)
    key: str | None = Field(default=None, max_length=64)
    tags: list[str] = Field(default_factory=list, max_length=10)
    pinned: bool = False


class SearchBody(BaseModel):
    query: str = Field(min_length=1, max_length=1_000)
    kinds: list[MemoryKind] = Field(default_factory=list)
    limit: int = Field(default=10, ge=1, le=50)


class ForgetBody(BaseModel):
    topic: str = Field(min_length=2, max_length=200)


class ProfileValue(BaseModel):
    value: str = Field(min_length=1, max_length=500)


class RuleBody(BaseModel):
    instruction: str = Field(min_length=3, max_length=1_000)
    agent: str | None = None  # admin only: rule for every user of this agent


async def _remember(coro: Any) -> MemoryItem:
    try:
        item: MemoryItem = await coro
    except MemoryRejected as exc:
        raise GuardrailBlocked(stage="memory", categories=(f"memory:{exc}",)) from exc
    return item


@router.get("")
async def list_memories(
    container: ContainerDep, principal: PrincipalDep, kind: MemoryKind | None = None, limit: int = 100, offset: int = 0
) -> list[dict[str, Any]]:
    items = await container.ports.long_term_memory.list(
        principal.tenant_id,
        user_namespace(principal.user_id),
        kinds=(kind,) if kind else (),
        limit=min(limit, 500),
        offset=offset,
    )
    return [_view(i) for i in items]


@router.post("", status_code=201)
async def save(body: SaveBody, container: ContainerDep, principal: PrincipalDep) -> dict[str, Any]:
    item = await _remember(
        container.memory.core.remember(
            principal,
            MemoryKind(body.kind),
            body.content,
            key=body.key,
            tags=body.tags,
            source=MemorySource.EXPLICIT,
            importance=0.8,
            confidence=1.0,
            pinned=body.pinned,
        )
    )
    return _view(item)


@router.post("/search")
async def search(body: SearchBody, container: ContainerDep, principal: PrincipalDep) -> list[dict[str, Any]]:
    hits = await container.memory.core.recall(principal, body.query, kinds=body.kinds, limit=body.limit, touch=False)
    return [{**_view(h.item), "score": h.score} for h in hits]


@router.delete("/{memory_id}")
async def forget(memory_id: str, container: ContainerDep, principal: PrincipalDep) -> dict[str, int]:
    return {"forgotten": await container.memory.core.forget(principal, [memory_id])}


@router.post("/forget")
async def forget_about(body: ForgetBody, container: ContainerDep, principal: PrincipalDep) -> dict[str, int]:
    return {"forgotten": await container.memory.forgetting.forget_about(principal, body.topic)}


@router.delete("")
async def forget_everything(container: ContainerDep, principal: PrincipalDep, confirm: bool = False) -> dict[str, int]:
    if not confirm:
        raise GuardrailBlocked(stage="memory", categories=("memory:confirm_required",))
    n = await container.memory.forgetting.forget_user(principal.tenant_id, principal.user_id, actor=principal.user_id)
    return {"forgotten": n}


@router.get("/profile")
async def get_profile(container: ContainerDep, principal: PrincipalDep) -> UserProfile:
    return await container.memory.profiles.get(principal)


@router.put("/profile/{key}")
async def set_profile(key: str, body: ProfileValue, container: ContainerDep, principal: PrincipalDep) -> dict[str, Any]:
    return _view(await _remember(container.memory.profiles.set(principal, key, body.value)))


@router.delete("/profile/{key}")
async def delete_profile(key: str, container: ContainerDep, principal: PrincipalDep) -> dict[str, int]:
    return {"forgotten": await container.memory.profiles.delete(principal, key)}


@router.put("/procedures/{name}")
async def set_rule(name: str, body: RuleBody, container: ContainerDep, principal: PrincipalDep) -> dict[str, Any]:
    return _view(
        await _remember(container.memory.procedural.set_rule(principal, name, body.instruction, agent=body.agent))
    )


@router.get("/sessions/{session_id}/summary")
async def session_summary(session_id: str, container: ContainerDep, principal: PrincipalDep) -> dict[str, str | None]:
    return {"summary": await container.memory.summaries.latest(principal, session_id)}


@router.post("/admin/sweep")
async def sweep(container: ContainerDep, principal: AdminDep, all_tenants: bool = False) -> dict[str, Any]:
    """Run forgetting now (decay, expiry, capacity). Normally the retention worker does this."""
    tenant = None if all_tenants and "platform_admin" in principal.roles else principal.tenant_id
    report = await container.memory.forgetting.sweep(tenant_id=tenant)
    return report.__dict__
