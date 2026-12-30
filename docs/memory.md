# Memory

The memory subsystem (`src/genai_platform/application/memory/`) gives agents and chat persistent, governed memory. You can use each part on its own: call it from Python, expose it to agents as tools, or call it over HTTP. Nothing in it is on by default, and chat integration is off until you set `memory.chat_integration: true`.

## The memory types

| Type | What it holds | API (`container.memory.…`) | Store |
|---|---|---|---|
| Short-term / working | The current session's messages, trimmed to a token window | `working.add / window / replace / clear` | `adapters.stm` (memory \| redis) |
| Summaries | A rolling summary when a session grows long; older turns are compressed | `summaries.maybe_compress / latest` | long-term store, kind `summary` |
| Semantic | Facts about the user or the world ("team runs Redis 7") | `semantic.learn / facts` | long-term, kind `semantic` |
| Episodic | What happened: outcomes, incidents, past runs | `episodic.record / similar` | long-term, kind `episodic` |
| Procedural | How to behave: rules for a user or an agent | `procedural.set_rule / applicable` | long-term, kind `procedural` |
| User profile | Keyed attributes (timezone, role, name) | `profiles.get / set / infer / delete` | long-term, kind `profile` |
| Associative | An entity graph that links memories through shared entities and tags | `associative.link / related / spread` | `adapters.graph` (memory \| neo4j) |
| Forgetting | Expiry, decay, capacity limits, erasure, forgetting a topic | `forgetting.sweep / forget_user / forget_about` | all of the above |

Long-term memory sits behind `LongTermMemoryPort`. Two adapters implement it: `memory` for development and tests, and `postgres` (pgvector plus full-text search, migration `0003_memory`). To add another backend, implement the port and register it in `bootstrap/registry.py`.

## Namespaces and isolation

Every item belongs to a namespace within a tenant:

- `user:<id>` is private to that user.
- `agent:<name>` holds an agent's procedures. Only admins can write here.
- `session:<id>` is scoped to one session.
- `tenant` is shared and readable by everyone in the tenant. Only admins can write here.

Users can never read each other's namespaces. Admin roles are set in `memory.admin_roles`.

## Write safety (on every write)

1. Secrets (API keys, tokens) and prompt-injection text are always rejected (`MemoryRejected`).
2. PII follows `memory.pii_policy` (`redact` by default). An explicit profile value that the user sets is the exception and is kept as given.
3. Near-duplicates reinforce the existing memory instead of piling up (`dedupe_threshold`).
4. A keyed memory (such as a profile key) replaces the older value through `supersedes`. An inferred value never overrides one the user set explicitly.
5. Extraction only reads the user's own messages. Assistant text and tool output are never mined, which prevents a model from writing its own memories.

## Recall and decay

Each memory has a retention strength:

```
strength = importance × 0.5^(age / half_life) + 0.15 × log1p(access_count)
```

Explicit memories decay 4× slower, and pinned memories always have a strength of 1. The recall score is `relevance_weight × relevance + (1 − relevance_weight) × strength`, where relevance is the higher of embedding cosine similarity and keyword overlap. Recalled memories are injected wrapped as untrusted data, so a stored memory cannot act as an instruction.

## Forgetting

The retention worker runs `forgetting.sweep()` every `forget_interval_seconds`. The sweep drops:
- memories past their TTL,
- unpinned memories whose strength has fallen below `forget_threshold`,
- the weakest memories once a namespace exceeds `max_items_per_namespace`.

Two other paths remove memories:
- **GDPR erasure** (`DELETE /v1/privacy/subjects/{id}`) calls `forget_user`, and the DSAR export includes memories.
- **Users** can call `POST /v1/memory/forget` with a topic to remove everything relevant to it.

## Use it

**From Python:**

```python
mem = container.memory
await mem.semantic.learn(principal, "Prefers answers with code samples", tags=["style"])
await mem.profiles.set(principal, "timezone", "Europe/Berlin")
ctx = await mem.context_for(principal, query="how do I deploy?", session_id="s1")
system_addendum = ctx.render()
await mem.observe_turn(principal, session_id="s1", user_message=q, assistant_message=a)  # learn + summarize
```

**As agent tools:** `memory_save`, `memory_search`, `memory_forget`, `profile_get` and `profile_update` are registered in the ToolRegistry with per-tool policies. Grant them per agent in `configs/tools.yaml`. They go through the same ToolGate as any other tool (permission, rate caps, schema, argument guardrails, approval).

**Over HTTP (`/v1/memory`):**

| Method and path | Purpose |
|---|---|
| `GET` · `POST` | List or save memories |
| `POST /search` | Search memories |
| `DELETE /{id}` | Delete one memory |
| `POST /forget` | Forget a topic |
| `DELETE ?confirm=true` | Delete all of your memories |
| `GET /profile` | Read your profile |
| `PUT` · `DELETE /profile/{key}` | Set or remove a profile key |
| `PUT /procedures/{name}` | Set an agent procedure (admin only) |
| `GET /sessions/{id}/summary` | Read a session's summary |
| `POST /admin/sweep` | Run the forgetting sweep (admin only) |

**In chat:** set `memory.chat_integration: true` and send a `session_id`. Chat then injects the memory context after the system prompt and learns from each completed turn. Memory has a 2-second time budget; if it fails, chat continues without memory.

## Metrics

Memory emits these Prometheus metrics:
- `genai_memory_written_total`, `…_reinforced_total`, `…_superseded_total`
- `…_rejected_total{reason}`, `…_forgotten_total`
- `…_observe_error_total`, `…_context_error_total`

The Grafana dashboard has a "Memory" panel, and the `GenAIMemoryErrors` alert fires on these error counters.
