# RAG application

## Streamlit

Follow the [workspace instructions](../README.md) and select **Knowledge base**. Upload a document, inspect indexing status and ask for evidence. The page uses owner-scoped uploads. The CLI below uses a tenant ACL by default. See [ui.py](ui.py).

## CLI companion

This runnable CLI indexes a sample Markdown support guide through the platform and asks a question through the grounded RAG endpoint. It prints the answer and citation metadata.

## Run it

Start the API from the repository root:

```bash
make install
make run
```

In another terminal:

```bash
.venv/bin/python -m examples.rag.app "What response time does support target?"
```

Use your own file and question:

```bash
.venv/bin/python -m examples.rag.app --file ./handbook.md --document-id handbook-v1 "When are reports due?"
```

The sample is ingested synchronously, so it does not require the ingest worker. The default local vector/lexical stores are in memory. Re-run ingestion after an API restart. For persistent data or queued ingestion, configure a persistent adapter and operate the corresponding workers.

## Files and trace

1. `data/knowledge.md` is the sample source. Replace it with content you are allowed to process.
2. `app.py` reads and submits the document to `POST /v1/ingest`, then submits the question to `POST /v1/rag/answer`.
3. `src/genai_platform/adapters/inbound/http/fastapi/routes/ingest.py` constructs a tenant-scoped document and calls the ingest pipeline.
4. `src/genai_platform/application/use_cases/ingest_pipeline.py` parses, guards, chunks, embeds, indexes, and records the document/index profile.
5. `src/genai_platform/adapters/inbound/http/fastapi/routes/rag.py` dispatches the question to `src/genai_platform/application/use_cases/rag_answer.py`.
6. `src/genai_platform/application/use_cases/retrieval.py` selects dense/lexical/hybrid retrieval; `src/genai_platform/application/guards/acl_guard.py` enforces visible-document access.
7. Chunking and retrieval defaults are in `configs/rag.yaml`; provider and adapter selections are in `configs/models.yaml` and `configs/base.yaml`; wiring is in `src/genai_platform/bootstrap/container.py` and `registry.py`.
8. Check `tests/unit/test_chat_and_rag.py`, `tests/contract/test_storage_contracts.py`, and `tests/integration/test_end_to_end.py` for expected behavior.

## Tunable options

| Option | Current default | Where / implications |
|---|---|---|
| Corpus file | `data/knowledge.md` | `--file`; use a parser configured under `ingest.parsers` for additional formats. |
| Document key/source | Example ID and source path | Change `--document-id` and `--source`; choose stable IDs and accurate provenance. |
| ACL | `tenant:default` | `--acl` accepts comma-separated ACL principals. Use least privilege (user/group/tenant); the sample `tenant:default` makes it visible to all users in that tenant. |
| Ingest timing | synchronous | API request waits for indexing; async mode requires a queue and worker. |
| Chunking | configured in `configs/rag.yaml` | Tune size, overlap, strategy, and parent expansion to corpus structure; reindex after profile changes. |
| Embeddings | selected by `adapters.embeddings` | Use the same dimensions/model profile for indexing and querying. Live providers require credentials/extras. |
| Retrieval | configured in `configs/rag.yaml` | Tune `mode`, candidate count, dense/lexical weights, top-k, and RRF; validate using evals. |
| Reranking | configured in `configs/rag.yaml` and adapter selection | External or cross-encoder rerankers affect latency and dependencies. |
| Grounding | citations required by configured policy | Keep the grounded flag and citations; add evals for abstention, source correctness, and ACL isolation. |
| Storage | local memory defaults | Production should select persistent adapters and validate migrations, backups, tenant partitioning, and retention. |

## Grow this project

1. Replace the sample text with a safe corpus and define ownership, freshness, retention, and access rules.
2. Add ingestion formats and validate parser outputs, malformed files, PII/injection policy, and upload limits.
3. Select embedding/vector/lexical adapters and persist document metadata, chunks, and index profiles.
4. Build a representative `evals/datasets/rag_golden.jsonl` and run retrieval evals before changing chunking or ranking settings.
5. Test tenant isolation and ACL revocation—not only relevance.
6. Add queued ingestion, deletion, reindexing, monitoring, and failure recovery when corpus scale requires them.

See [project-type guidance](../../docs/guidance/project-types.md#2-rag-application) for a file-by-file build path.
