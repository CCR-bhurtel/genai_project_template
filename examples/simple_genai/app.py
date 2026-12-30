"""Tiny command-line GenAI application using the platform chat API."""

from __future__ import annotations

import argparse
import os
import sys
from typing import Any

from examples._shared.client import PlatformClient, print_json


def main() -> int:
    parser = argparse.ArgumentParser(description="Ask the configured platform chat model.")
    parser.add_argument("prompt", nargs="*", help="prompt text; reads stdin when omitted")
    parser.add_argument("--model-tier", default=os.environ.get("GENAI_EXAMPLE_MODEL_TIER"))
    parser.add_argument("--temperature", type=float, default=float(os.environ.get("GENAI_EXAMPLE_TEMPERATURE", "0")))
    parser.add_argument("--max-output-tokens", type=int, default=256)
    args = parser.parse_args()

    prompt = " ".join(args.prompt).strip() if args.prompt else sys.stdin.read().strip()
    if not prompt:
        parser.error("provide prompt words or pipe prompt text on stdin")

    messages = [{"role": "user", "content": prompt}]
    payload: dict[str, Any] = {
        "messages": messages,
        "temperature": args.temperature,
        "max_output_tokens": args.max_output_tokens,
    }
    if args.model_tier:
        payload["model_tier"] = args.model_tier

    result = PlatformClient().post("/v1/chat", payload)
    print(result.get("text", ""))
    if os.environ.get("GENAI_EXAMPLE_SHOW_METADATA") == "1":
        print_json({key: result.get(key) for key in ("model", "usage", "finish_reason", "response_id")})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
