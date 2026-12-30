"""Run one bounded platform agent using the existing local agent catalog."""

from __future__ import annotations

import argparse
import os
from typing import Any

from examples._shared.client import PlatformClient, print_json


def main() -> int:
    parser = argparse.ArgumentParser(description="Run a bounded agent task through the platform API.")
    parser.add_argument("task", nargs="*", help="task text")
    parser.add_argument("--entry-agent", default=os.environ.get("GENAI_EXAMPLE_ENTRY_AGENT", "researcher"))
    parser.add_argument("--max-steps", type=int, default=4)
    parser.add_argument("--max-cost-usd", type=float, default=0.25)
    parser.add_argument("--async", dest="async_mode", action="store_true", help="enqueue instead of waiting")
    args = parser.parse_args()

    task = " ".join(args.task).strip() or "Find the response target in the knowledge base and summarize it."
    payload: dict[str, Any] = {
        "task": task,
        "entry_agent": args.entry_agent,
        "max_steps": args.max_steps,
        "max_cost_usd": args.max_cost_usd,
        "async_mode": args.async_mode,
    }
    result = PlatformClient().post("/v1/agents/run", payload)
    print_json(result)
    if args.async_mode:
        print("Queued runs require a running agent worker; the response includes the run_id.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
