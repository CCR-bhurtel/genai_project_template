"""Structural loop detection for agents.

Three independent detectors:

* **Repeated call**: the same ``(tool, canonical_args, state_bucket)`` fingerprint seen
  ``repeated_call_limit`` times. Canonicalization (sorted keys, normalized whitespace/case)
  defeats trivially-different retries of the same call.
* **Ping-pong**: the last ``2 * ping_pong_cycles`` entries of a sequence alternate between
  exactly two values (A, B, A, B, ...). Applied to agent handoffs and to action fingerprints.
* **Stall**: ``stall_window`` consecutive steps without progress, where progress means producing
  at least ``stall_min_token_delta`` new output tokens *or* reaching a new state.
"""

from __future__ import annotations

from collections import Counter, deque

from genai_platform.domain.models.budgets import LoopSignature, StopReason
from genai_platform.domain.policies.loop_policy import LoopPolicy


def is_ping_pong(seq: list[str], cycles: int) -> bool:
    n = 2 * cycles
    if len(seq) < n:
        return False
    tail = seq[-n:]
    a, b = tail[0], tail[1]
    if a == b:
        return False
    return all(x == (a if i % 2 == 0 else b) for i, x in enumerate(tail))


class LoopDetector:
    def __init__(self, policy: LoopPolicy) -> None:
        self.policy = policy
        self._counts: Counter[str] = Counter()
        self._actions: deque[str] = deque(maxlen=4 * policy.ping_pong_cycles)
        self._agents: deque[str] = deque(maxlen=4 * policy.ping_pong_cycles)
        self._seen_states: set[str] = set()
        self._no_progress = 0
        self.last_trip: str = ""

    def observe_action(self, sig: LoopSignature) -> StopReason | None:
        digest = sig.digest
        self._counts[digest] += 1
        self._actions.append(digest)
        if self._counts[digest] >= self.policy.repeated_call_limit:
            self.last_trip = f"{sig.tool} repeated {self._counts[digest]}x with identical args"
            return StopReason.REPEATED_CALL
        if is_ping_pong(list(self._actions), self.policy.ping_pong_cycles):
            self.last_trip = "alternating between two identical actions"
            return StopReason.PING_PONG
        return None

    def observe_handoff(self, to_agent: str) -> StopReason | None:
        self._agents.append(to_agent)
        if is_ping_pong(list(self._agents), self.policy.ping_pong_cycles):
            self.last_trip = f"agents ping-ponging: {list(self._agents)[-2:]}"
            return StopReason.PING_PONG
        return None

    def observe_step(self, *, output_tokens: int, state_hash: str) -> StopReason | None:
        new_state = state_hash not in self._seen_states
        self._seen_states.add(state_hash)
        progressed = new_state or output_tokens >= self.policy.stall_min_token_delta
        self._no_progress = 0 if progressed else self._no_progress + 1
        if self._no_progress >= self.policy.stall_window:
            self.last_trip = f"no progress for {self._no_progress} steps"
            return StopReason.STALL
        return None
