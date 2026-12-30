"""Call the local deterministic multi-agent demo server."""

from __future__ import annotations

import argparse

from examples._shared.client import PlatformClient, print_json


def main() -> int:
    parser = argparse.ArgumentParser(description="Demonstrate the configured researcher-to-operator handoff.")
    parser.add_argument("task", nargs="*", help="task to give the researcher")
    parser.add_argument("--entry-agent", default="researcher")
    parser.add_argument("--max-steps", type=int, default=4)
    args = parser.parse_args()

    task = " ".join(args.task).strip() or "Research the request and hand off the summary to the operator."
    result = PlatformClient().post(
        "/v1/agents/run",
        {
            "task": task,
            "entry_agent": args.entry_agent,
            "max_steps": args.max_steps,
            "async_mode": False,
        },
    )
    print_json(result)
    trajectory = result.get("trajectory", [])
    print("\nObserved agent trajectory:", " -> ".join(trajectory))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
