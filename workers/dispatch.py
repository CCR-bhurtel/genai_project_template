"""Both worker entry points consume the same queue and must understand every job kind."""

from genai_platform.application.jobs.leased_runner import JobHandler
from genai_platform.bootstrap.container import Container


def shared_handlers(container: Container) -> dict[str, JobHandler]:
    from workers.agent_worker import make_agent_handler
    from workers.ingest_worker import handlers

    return {"agent.run": make_agent_handler(container), **handlers(container)}
