# Support desk

Follow the [workspace setup](../README.md) and select **Support desk**. With an empty local index, select **Prepare reply**. Expect a request for evidence. Select **Index sample guide**, then prepare the same question again. Compare the draft with the quoted passage before exporting.

You can also call the workflow directly after indexing as the same user.

```bash
curl -fsS http://127.0.0.1:8000/v1/workflows/support \
  -H 'Content-Type: application/json' -H 'X-Tenant-ID: default' -H 'X-User-ID: example-user' \
  -d '{"question":"How soon should I expect a response?"}'
```

[The route](../../src/genai_platform/adapters/inbound/http/fastapi/routes/workflows.py) validates up to 8,000 characters and limits total time to 120 seconds. [The use case](../../src/genai_platform/application/use_cases/support.py) retrieves under the caller's ACL, then uses two bounded chat completions. Each stage uses existing routing, quota and guardrails. Prompt references and token usage span the stages.

| Status | Meaning | UI action |
|---|---|---|
| insufficient_evidence | The answer lacks valid citations. | Stop before drafting and check the index. |
| incomplete | A generation ended early or returned empty text. | Withhold export and inspect model limits. |
| needs_review | Both stages returned text. | Show sources and review notes for manual editing. |

A valid citation means the source was in the packed context. It cannot establish that every generated claim follows from that source. The reviewer can also make mistakes. This workflow never sends a message. For a production help desk, bind the reviewed text and ticket ID to an authorized, idempotent delivery operation. Keep the original sources and decision record under your retention policy.
