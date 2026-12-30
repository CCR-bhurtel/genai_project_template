"""Index a local knowledge file and ask a grounded question through the platform API."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Any

from examples._shared.client import PlatformClient, print_json

DEFAULT_DOCUMENT = Path(__file__).parent / "data" / "knowledge.md"
DEFAULT_QUESTION = "What is the support team's published response target?"


def main() -> int:
    parser = argparse.ArgumentParser(description="Ingest a file and ask a citation-grounded question.")
    parser.add_argument("question", nargs="*", help="question text; defaults to a sample question")
    parser.add_argument("--file", type=Path, default=DEFAULT_DOCUMENT)
    parser.add_argument("--document-id", default="example-getting-started")
    parser.add_argument("--acl", default=os.environ.get("GENAI_EXAMPLE_RAG_ACL", "tenant:default"))
    parser.add_argument("--source", default="examples/rag/data/knowledge.md")
    parser.add_argument("--model-tier", default=os.environ.get("GENAI_EXAMPLE_MODEL_TIER"))
    parser.add_argument("--skip-ingest", action="store_true", help="query an already indexed document")
    args = parser.parse_args()

    question = " ".join(args.question).strip() if args.question else DEFAULT_QUESTION
    client = PlatformClient()

    if not args.skip_ingest:
        text = args.file.read_text(encoding="utf-8")
        client.post(
            "/v1/ingest",
            {
                "document_id": args.document_id,
                "text": text,
                "acl": [item.strip() for item in args.acl.split(",") if item.strip()],
                "source": args.source,
                "metadata": {"example": "rag"},
                "async_mode": False,
            },
        )

    payload: dict[str, Any] = {"question": question}
    if args.model_tier:
        payload["model_tier"] = args.model_tier
    result = client.post("/v1/rag/answer", payload)
    print(result.get("answer", ""))
    print_json({"grounded": result.get("grounded"), "citations": result.get("citations", [])})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
