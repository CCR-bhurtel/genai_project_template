"""Dead-letter queue implementations (``adapters.dlq: memory | redis``)."""

from genai_platform.adapters.outbound.queue.memory import InMemoryDeadLetter
from genai_platform.adapters.outbound.queue.redis_queue import RedisDeadLetter

__all__ = ["InMemoryDeadLetter", "RedisDeadLetter"]
