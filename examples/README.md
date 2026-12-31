# Run the Streamlit workspace

Use Python 3.12 and uv from the repository root. The UI calls FastAPI over HTTP. It never opens a database, constructs a model or imports the backend container.

```bash
# Terminal 1
uv sync --locked --extra dev --extra examples
make run
```

```bash
# Terminal 2
make ui
```

Visit [the workspace](http://127.0.0.1:8501) and choose **Check API**. The expected status is `ready`. Inspect request schemas in [FastAPI docs](http://127.0.0.1:8000/docs). Existing virtual environments can use `make install-examples` instead of syncing. Avoid running the setup command in an environment with unrelated packages.

| Page | Try this | API calls |
|---|---|---|
| [Chat](simple_genai/ui.py) | Send a question, follow up, expand response details and submit a correction. | POST /v1/chat/stream and /v1/feedback |
| [Knowledge base](rag/ui.py) | Index the sample guide, ask the default question and inspect the quote. Upload Markdown, HTML or plain text under Manage documents. | POST and GET /v1/documents, DELETE /v1/documents/{id}, POST /v1/rag/answer and /v1/feedback |
| [Cost estimator](single_agent/ui.py) | Run the default calculation. Expect USD 3.90. Lower the step cap to one and observe a partial stop. | POST /v1/agents/run with estimator |
| [Research team](multi_agent/ui.py) | Index the guide once and run the question. Look for investigator:search_knowledge → investigator:handoff → editor:final. | POST /v1/documents and /v1/agents/run |
| [Support desk](complex_genai/README.md) | Try a ticket before indexing, then add the guide and prepare it again. Check reviewer notes, edit and download. | POST /v1/documents and /v1/workflows/support |

The [entry point](app.py) owns navigation and errors. [Shared widgets](_shared/ui.py) reuse the [FastAPI client](_shared/client.py). Each original directory also contains a command-line client. The separate scripted multi-agent factory is optional and is only for the legacy two-role CLI demo.

## What runs locally

The default model echoes chat, extracts a first sentence for RAG, selects tools deterministically and simulates drafting and review. Retrieval, calculator execution, prompt loading, tool policy, handoffs, metering and feedback run through the real server. Use a tool-capable provider for quality evaluation. Restarting or reloading the API clears local memory. Sample uploads get new IDs, so repeated indexing creates additional records.

## Connection and identity

Set variables in the **UI process** before starting Streamlit. Only supply the platform token here. Model credentials belong to the API and workers.

| Variable | Default | Purpose |
|---|---|---|
| GENAI_API_URL | http://127.0.0.1:8000 | Platform base URL |
| GENAI_EXAMPLE_TENANT | default | Local development tenant |
| GENAI_EXAMPLE_USER | example-user | Local development subject |
| GENAI_EXAMPLE_GROUPS | eng | Local comma-separated groups |
| GENAI_EXAMPLE_BEARER_TOKEN | unset | Replaces all identity headers. Remote connections require HTTPS and a token. |

**Keep this workspace on loopback.** All sessions share the server process identity. For a hosted product, authenticate each browser session and construct a client with that user's short-lived access token. Clear history and cached views on account changes. Never cache a caller's authenticated client globally. Default uploads grant access to that API subject. Search includes all visible sources, including earlier uploads.

## Troubleshooting

- If readiness fails, check the API terminal and the base URL. HTTP 401 or 403 usually indicates a token, tenant or policy mismatch.
- If no citations appear, inspect document status, owner and ACL. Index again after a local reload. Quarantined content stays out of retrieval.
- After a timeout, look up the request ID in server logs before retrying an action. The client never automatically retries writes.
- Run `.venv/bin/python -m pytest tests/integration/test_workspace.py -q` to exercise all five pages with an isolated loopback API.

Continue with the [project recipes](../docs/guidance/project-types.md) and [release checklist](../docs/guidance/production.md).
