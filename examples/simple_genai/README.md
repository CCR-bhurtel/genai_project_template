# Simple GenAI application

## Streamlit

Follow the [workspace instructions](../README.md) and select **Chat**. Send a question, follow up and submit feedback. The streaming page keeps the last ten exchanges in the request context. See [ui.py](ui.py).

## CLI companion

A small command-line chat client that sends a user prompt to the platform's `POST /v1/chat` endpoint. It lets you start with model-backed chat before deciding whether you need retrieval, tools, or persistent memory.

## Run it

From the repository root, start the platform API in one terminal:

```bash
make install
make run
```

Then use another terminal:

```bash
.venv/bin/python -m examples.simple_genai.app "Explain the difference between a queue and a worker"
```

Prompt text can also be supplied through stdin:

```bash
printf 'Summarize this request' | .venv/bin/python -m examples.simple_genai.app
```

## Files and trace

1. `app.py` parses the prompt and tunable request options.
2. `examples/_shared/client.py` supplies HTTP URL and local identity headers.
3. `POST /v1/chat` is handled by `src/genai_platform/adapters/inbound/http/fastapi/routes/chat.py`.
4. The route calls `container.chat.complete()`; orchestration is in `src/genai_platform/application/use_cases/chat_stream.py`.
5. The gateway/provider wiring is in `src/genai_platform/application/resilience/llm_gateway.py`, `src/genai_platform/bootstrap/registry.py`, and `src/genai_platform/bootstrap/container.py`.
6. Model behavior/settings live in `configs/models.yaml`; defaults and bounds are validated in `src/genai_platform/bootstrap/settings.py`.

## Tunable options

| Option | How to tune | Notes |
|---|---|---|
| Prompt | Positional prompt or stdin | Required. |
| Assistant persona | `configs/prompts.yaml` (`chat.system`) | The API intentionally does not trust client-supplied system messages by default. Change the configured prompt and evaluate it rather than allowing clients to override system policy. |
| Model tier | `--model-tier` or `GENAI_EXAMPLE_MODEL_TIER` | Must exist in configured `models.tiers` and be permitted by routing/tenant policy. |
| Temperature | `--temperature` or `GENAI_EXAMPLE_TEMPERATURE` | API accepts 0 through 2; cache behavior is separately configured. |
| Output size | `--max-output-tokens` | Bounded by model and platform context limits. |
| API URL and identity | Shared variables in [examples/README.md](../README.md) | Development identity headers must not be trusted at a public boundary. |
| Provider | `configs/models.yaml` and optional extras in `pyproject.toml` | Set the real provider/model and inject secrets through a secret manager/environment. Do not commit credentials. |

## Grow this project

- Add an API or UI inbound adapter while keeping the chat workflow in the application layer.
- Add session IDs and decide how conversation history is stored and retained.
- Add feedback, tracing, prompt versioning, and role-based access if they meet product needs.
- Add request limits and cost budgets; make live providers opt-in and test provider failure paths.

This is a client of the existing platform, not a separately composed FastAPI service. Follow [project-type guidance](../../docs/guidance/project-types.md#1-simple-genai-application) to turn it into a product-specific API.
