"""Bounded support workflow. Keep evidence separate from generated suggestions."""

from typing import Literal

from pydantic import BaseModel

from genai_platform.application.prompts.registry import PromptRegistry
from genai_platform.application.security.spotlight import wrap_untrusted
from genai_platform.application.use_cases.chat_stream import ChatService
from genai_platform.application.use_cases.rag_answer import RagAnswerUseCase
from genai_platform.domain.models.messages import ChatRequest, Citation, FinishReason, Message, TokenUsage
from genai_platform.domain.models.tenancy import Principal


class SupportReport(BaseModel):
    status: Literal["insufficient_evidence", "incomplete", "needs_review"]
    evidence: str
    citations: tuple[Citation, ...]
    draft: str = ""
    review: str = ""
    usage: TokenUsage
    prompt_refs: tuple[str, ...]


async def prepare_reply(
    principal: Principal, question: str, *, rag: RagAnswerUseCase, chat: ChatService, prompts: PromptRegistry
) -> SupportReport:
    answer = await rag.answer(principal, question)
    report = SupportReport(
        status="insufficient_evidence",
        evidence=answer.answer,
        citations=answer.citations,
        usage=answer.usage,
        prompt_refs=answer.prompt_refs,
    )
    if not answer.grounded or not answer.citations:
        return report

    context = [wrap_untrusted(question, source="question"), wrap_untrusted(answer.answer, source="evidence")]
    context.extend(wrap_untrusted(c.quote, source=f"citation:{c.marker}") for c in answer.citations)
    for stage in ("draft", "review"):
        prompt = await prompts.render(f"support.{stage}", tenant_id=principal.tenant_id, routing_key=principal.user_id)
        message = Message(role="user", content="\n".join([prompt.text, *context]))
        result = await chat.complete(principal, ChatRequest(messages=(message,), max_output_tokens=768))
        report.usage += result.usage
        report.prompt_refs += (prompt.ref, *result.prompt_refs)
        if result.finish_reason != FinishReason.STOP or not result.text.strip():
            report.status = "incomplete"
            return report
        if stage == "draft":
            report.draft = result.text
            context.append(wrap_untrusted(result.text, source="draft"))
        else:
            report.review = result.text
    report.status = "needs_review"
    return report
