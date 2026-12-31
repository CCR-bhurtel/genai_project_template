"""Fixed-stage workflows with an overall deadline."""

import asyncio

from fastapi import APIRouter
from pydantic import BaseModel, ConfigDict, Field

from genai_platform.adapters.inbound.http.fastapi.dependencies import ContainerDep, PrincipalDep
from genai_platform.application.use_cases.support import SupportReport, prepare_reply
from genai_platform.domain.errors import DeadlineExceeded

router = APIRouter(prefix="/v1/workflows", tags=["workflows"])


class SupportBody(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")
    question: str = Field(min_length=1, max_length=8000)


@router.post("/support")
async def support(body: SupportBody, container: ContainerDep, principal: PrincipalDep) -> SupportReport:
    try:
        async with asyncio.timeout(120):
            return await prepare_reply(
                principal, body.question, rag=container.rag, chat=container.chat, prompts=container.prompts
            )
    except TimeoutError as exc:
        raise DeadlineExceeded("support workflow timed out") from exc
