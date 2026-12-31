# Runbooks

The Prometheus alerts in `deploy/observability/prometheusrule.yaml` link to the sections below. Commands assume `NS=genai-prod`. Run the CLI from any worker pod:

```bash
kubectl -n $NS exec -it deploy/genai-worker-agent -- genai-platform <command>
```

## Deploy

Pushing to `main` runs the deploy workflow (`.github/workflows/deploy.yml`):

1. **CI.** Lint, type check, unit/contract/chaos tests, live Postgres and Redis integration (including an Alembic up/down roundtrip), the eval gate (thresholds plus regression against the baseline), and image build, smoke test and Trivy scan.
2. **Build.** Build the `api` and `worker` images, push them to GHCR, and sign them with cosign; each push includes an SBOM and provenance.
3. **Staging.** Pin image digests, then run the `genai-migrate` Job. The Deployments are applied only after the Job succeeds, then the workflow waits for the rollout and runs a smoke test.
4. **Production.** The same image digests and steps, behind the `production` GitHub Environment approval.

**First-time setup**
1. Create the GitHub Environments `staging` and `production`, each with a `KUBECONFIG_B64` secret, and add required reviewers to `production`.
2. Provide the `genai-platform-secrets` Secret in each namespace, for example from External Secrets. It must contain `GENAI__POSTGRES__DSN`, `GENAI__REDIS__URL` and the provider API keys.
3. Configure all model tiers and the reconciliation receiver using the [release checklist](guidance/production.md). Edit `configs/environments/prod.yaml`: set the JWT issuer, audience and JWKS URL, `http.trusted_hosts` and `http.cors_origins`.
4. Edit `deploy/k8s/overlays/prod/ingress.yaml`: set the host and TLS issuer.
5. Match the NetworkPolicy namespace selectors (`ingress-nginx`, `monitoring`) to your cluster.

**Migrations must be backward compatible**, because the old pods keep serving while the Job runs. Use expand, then migrate, then contract: add columns or tables in release N and drop the old ones in release N+1.

## Rollback

| What | How |
|---|---|
| Application (automatic) | A failed rollout or smoke test runs `kubectl rollout undo` on every Deployment. |
| Application (manual) | `kubectl -n $NS rollout undo deploy/<name>`, or re-run the deploy workflow on an older commit. |
| Prompt | `genai-platform prompts rollback <name>` or `POST /v1/admin/prompts/{name}/rollback`. The production label moves back; versions are immutable. |
| Config | `python -m evals.cli config rollback <snapshot-id>` writes `configs/overrides/<env>.yaml`. Commit it and deploy, or mount it. `config clear` removes it. |
| Eval dataset | `python -m evals.cli datasets rollback <name>` |
| Schema | `genai-platform migrate downgrade --revision <rev>`. Last resort: check what the downgrade drops first. `0003 → 0002` drops the `memories` table. |

## High error rate

Alert: `GenAIHighErrorRate`, 5xx responses above 2%.

1. Find the route: on the Grafana dashboard ("GenAI Platform"), check *Requests / s by status*.
2. Check the logs: `kubectl -n $NS logs deploy/genai-api --since=15m | grep '"level": "error"'`. Every error has a `request_id`.
3. If it started right after a deploy, roll back (see [Rollback](#rollback)).
4. If `/readyz` is failing, a dependency is down (Postgres or Redis). Check the readiness checks: `kubectl exec deploy/genai-api -- python -c "import urllib.request as u;print(u.urlopen('http://127.0.0.1:8000/readyz').read())"`.

## Latency

Alert: `GenAIHighLatencyP95`.

- Check the *p95 time-to-first-token* panel. A slow LLM provider is the usual cause; see [LLM provider errors](#llm-provider-errors).
- Retrieval: Postgres CPU, missing HNSW index (check `\d+ chunks`), or reranker latency.
- Bulkhead saturation: raise `resilience.bulkhead.max_concurrent` or scale with the HPA.

## LLM provider errors

Alerts: `GenAILLMProviderErrors`, `GenAILLMCircuitOpen`, `GenAILLMFallbackSustained`.

- The `outcome` label on `genai_llm_requests_total` shows the error class: `RateLimited`, `ReadTimeout`, `CircuitOpen`, `ProviderError`, …
- Fallback tiers (`models.fallbacks`) serve traffic automatically. A long fallback period changes cost and quality, so check the vendor's status page.
- `RateLimited` means you need a higher vendor quota, or a lower `tenants.<id>.rpm`.
- Tenants with `allowed_providers` get **no** fallback outside their allowlist. They see 403 or 503 errors during an outage; this is intended.

## Settlement

Alert: `GenAIUsageSettlementFailures`.

The token ledger failed to settle a reservation, usually because Postgres was briefly unavailable. The reaper (`genai-worker-reaper`) refunds expired reservations, and the reconciliation worker audits ledger drift. If the counter keeps growing, check Postgres health and the reconciliation logs.

## Guardrail spike

Alerts: `GenAIGuardrailBlockSpike`, `GenAIGuardrailDetectorErrors`, `GenAIPromptInjectionInIngest`.

- **Block spike.** Check the *Findings by category* panel, and see who and what in `GET /v1/admin/audit?since=…` (events named `guardrail.blocked`). The audit log holds categories only, never the blocked text. A single tenant or user suggests probing or abuse: rate-limit or suspend them. Spikes across all tenants right after a deploy suggest a detector or config change: roll back the config.
- **Detector errors.** Stages configured fail-closed reject traffic while a detector errors. Fix the detector (for example, the moderation API key), or temporarily set that stage's `fail_closed: false` in `configs/guardrails.yaml` and record the change.
- **Injection in ingest.** Find the document via the audit log. The ingest policy (`ingest.injection_action`, `quarantine` by default) stores such documents but keeps them out of search. Chunks that the context guard blocks at query time are dropped (`rag.drop_injected_context`).

## Approvals backlog

Alert: `GenAIApprovalsBacklog`.

- List pending approvals with `GET /v1/approvals`, then decide each one with `POST /v1/approvals/{id}/decision`.
- Expired approvals are closed by the retention worker. The agent run then ends without executing the tool.
- If the backlog is structural, either add approvers (the tool policy's `approver_roles`) or lower the tool's risk so it no longer needs approval (`configs/tools.yaml`).

## Reindex

Alert: `GenAIStaleIndex`.

Some documents were indexed with an old embedding model or chunker, so dense retrieval ignores their chunks until they are rebuilt.

```bash
genai-platform reindex --tenant <id>        # stale documents only
genai-platform reindex --tenant <id> --all  # everything (after a chunking change)
# or: POST /v1/admin/reindex ; check progress with GET /v1/admin/index
```

Reindexing bumps the index generation, so RAG cache entries for that tenant stop matching. No manual cache flush is needed.

## Retention

Alert: `GenAIRetentionNotRunning` (pages).

1. Check `kubectl -n $NS get pods -l app.kubernetes.io/name=genai-worker-retention`. One replica holds the leader lease and the other is standby.
2. Check the logs for `leader` or `retention` errors, usually a Postgres or Redis connectivity problem.
3. Run a pass by hand: `genai-platform retention`, or `POST /v1/admin/retention/run`.
4. Record the outage in your compliance log. Data stays past its retention period until the pass runs.

## Dead letters

Alert: `GenAIDeadLetters`.

A job failed all its retries. Inspect the worker logs for its `job_id`. Fix the cause, then run `genai-platform replay-dlq --limit 100`. Jobs are idempotent: ingest is keyed by document and content hash, and agent runs are checkpointed.

## Memory errors

Alert: `GenAIMemoryErrors`.

Chat keeps working without memory, because memory has a time budget and errors are swallowed and counted. Check the `long_term_memory` adapter (Postgres) and, if graph memory is enabled, the graph store. To switch memory off in chat, set `memory.chat_integration: false`.

## Privacy requests

```bash
genai-platform privacy export --tenant <t> --subject <user>   # DSAR
genai-platform privacy erase  --tenant <t> --subject <user>   # right to erasure (audited)
```

See [compliance.md](compliance.md) for scope and known gaps, such as backups.
