"""``MemoryManager``: one entry point composing every memory type.

Typical use::

    ctx = await memory.context_for(principal, query=question, session_id=sid, agent="researcher")
    system_prompt += "\\n\\n" + ctx.render()
    ...
    await memory.observe_turn(principal, session_id=sid, user_message=q, assistant_message=answer)

Each part is also usable alone: ``memory.semantic``, ``memory.episodic``, ``memory.procedural``,
``memory.profiles``, ``memory.working``, ``memory.summaries``, ``memory.associative``,
``memory.forgetting``.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from genai_platform.application.memory.associative import AssociativeMemory
from genai_platform.application.memory.core import MemoryCore, MemoryRejected
from genai_platform.application.memory.extraction import Extractor
from genai_platform.application.memory.forgetting import ForgettingService
from genai_platform.application.memory.kinds import EpisodicMemory, ProceduralMemory, ProfileMemory, SemanticMemory
from genai_platform.application.memory.working import SummaryMemory, WorkingMemory
from genai_platform.application.security.spotlight import wrap_untrusted
from genai_platform.domain.models.memory import MemoryItem, MemoryKind, ScoredMemory, UserProfile, user_namespace
from genai_platform.domain.models.messages import Message
from genai_platform.domain.models.tenancy import Principal


@dataclass(frozen=True)
class MemoryContext:
    profile: UserProfile | None = None
    procedures: tuple[ScoredMemory, ...] = ()
    facts: tuple[ScoredMemory, ...] = ()
    episodes: tuple[ScoredMemory, ...] = ()
    summary: str | None = None
    recent: tuple[Message, ...] = ()
    used_ids: tuple[str, ...] = field(default_factory=tuple)

    def render(self, *, max_chars: int = 4_000) -> str:
        """Prompt block. Preferences are listed as preferences; recalled facts/episodes/summary are
        wrapped as untrusted data (they originate from user text and must not act as instructions)."""
        parts: list[str] = []
        if self.profile is not None:
            parts.append(ProfileMemory.render(self.profile))
        parts.append(ProceduralMemory.render(self.procedures))
        recalled = [f"- {s.item.content}" for s in (*self.facts, *self.episodes)]
        data = ""
        if self.summary:
            data += f"Conversation so far (summary): {self.summary}\n"
        if recalled:
            data += "Relevant memories:\n" + "\n".join(recalled)
        if data:
            parts.append(wrap_untrusted(data.strip(), source="memory"))
        text = "\n\n".join(p for p in parts if p)
        return text[:max_chars]

    @property
    def empty(self) -> bool:
        return not (
            self.procedures or self.facts or self.episodes or self.summary or (self.profile and self.profile.attributes)
        )


class MemoryManager:
    def __init__(
        self,
        *,
        core: MemoryCore,
        working: WorkingMemory,
        summaries: SummaryMemory,
        extractor: Extractor,
        associative: AssociativeMemory | None,
        forgetting: ForgettingService,
    ) -> None:
        self.core = core
        self.config = core.config
        self.working = working
        self.summaries = summaries
        self.extractor = extractor
        self.associative = associative
        self.forgetting = forgetting
        self.semantic = SemanticMemory(core)
        self.episodic = EpisodicMemory(core)
        self.procedural = ProceduralMemory(core)
        self.profiles = ProfileMemory(core)

    async def context_for(
        self,
        principal: Principal,
        *,
        query: str | None,
        session_id: str | None = None,
        agent: str | None = None,
        include_recent: bool = False,
    ) -> MemoryContext:
        if not self.config.enabled:
            return MemoryContext()
        profile = await self.profiles.get(principal)
        procedures = await self.procedural.applicable(principal, query, agent=agent)
        facts: list[ScoredMemory] = []
        episodes: list[ScoredMemory] = []
        if query:
            facts = await self.core.recall(principal, query, kinds=(MemoryKind.SEMANTIC,))
            episodes = await self.core.recall(principal, query, kinds=(MemoryKind.EPISODIC,), limit=3)
            if self.associative is not None and facts:
                facts += await self.associative.spread(principal, facts[:3], limit=3)
        summary = await self.summaries.latest(principal, session_id) if session_id else None
        recent: list[Message] = []
        if include_recent and session_id:
            recent = await self.working.window(principal, session_id, max_tokens=self.config.window_tokens)
        used = tuple(s.item.memory_id for s in (*procedures, *facts, *episodes))
        self.core.metrics.observe("memory.context_items", float(len(used)))
        return MemoryContext(
            profile=profile,
            procedures=tuple(procedures),
            facts=tuple(facts),
            episodes=tuple(episodes),
            summary=summary,
            recent=tuple(recent),
            used_ids=used,
        )

    async def observe_turn(
        self,
        principal: Principal,
        *,
        session_id: str | None,
        user_message: str,
        assistant_message: str | None = None,
        origin: str | None = None,
    ) -> list[MemoryItem]:
        """After a turn: append to working memory, extract durable memories, compress if long."""
        if not self.config.enabled:
            return []
        if session_id:
            await self.working.add(principal, session_id, Message(role="user", content=user_message))
            if assistant_message:
                await self.working.add(principal, session_id, Message(role="assistant", content=assistant_message))
        stored: list[MemoryItem] = []
        for cand in (await self.extractor(principal, user_message))[: self.config.max_extracted_per_turn]:
            try:
                if cand.kind is MemoryKind.PROFILE and cand.key:
                    stored.append(
                        await self.profiles.infer(
                            principal, cand.key, cand.content, confidence=cand.confidence, origin=origin
                        )
                    )
                else:
                    stored.append(
                        await self.core.remember(
                            principal,
                            cand.kind,
                            cand.content,
                            key=cand.key,
                            tags=cand.tags,
                            importance=cand.importance,
                            confidence=cand.confidence,
                            source=cand.source,
                            origin=origin or session_id,
                        )
                    )
            except MemoryRejected:
                continue  # unsafe candidate: dropped (metric recorded by the core)
            except Exception:  # extraction must never break the conversation
                self.core.metrics.increment("memory.extraction_error")
        if session_id:
            await self.summaries.maybe_compress(principal, session_id)
        return stored

    async def export_user(self, tenant_id: str, user_id: str) -> list[MemoryItem]:
        items: list[MemoryItem] = []
        offset = 0
        while True:
            page = await self.core.store.list(tenant_id, user_namespace(user_id), limit=500, offset=offset)
            items.extend(i.model_copy(update={"embedding": None}) for i in page)
            if len(page) < 500:
                return items
            offset += 500
