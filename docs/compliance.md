# Compliance controls

**What this document covers.** This document lists the technical controls the platform implements, so you can map them onto your compliance programme (GDPR, SOC 2, ISO 27001, HIPAA, the EU AI Act and others).

**What it does not claim.** Code alone cannot make a system compliant. Compliance also depends on hosting, contracts (DPAs, BAAs), policies, staff processes, audits and, in some regimes, certification. None of these are provided here. Each control below says what it does and where it lives in the code, so you can test it and cite it as evidence.

## Data subject rights (GDPR Art. 15, 17, 20)

| Control | Where |
|---|---|
| **Access and portability.** Exports a subject's data as JSON: feedback, approval requests, document metadata, episodic records, memories (embeddings excluded) and audit events. | `GET /v1/privacy/subjects/{id}/export` (privacy officer); `GET /v1/privacy/me/export` (self); `genai-platform privacy export` |
| **Erasure.** Deletes feedback and responses, approvals, episodic records and all memories. The receipt holds counts only, and the erasure is written to the audit log as proof of erasure. | `DELETE /v1/privacy/subjects/{id}`; `genai-platform privacy erase` |
| **User-initiated forgetting.** Users can delete memories one at a time, by topic, or all at once. | `/v1/memory` (see [memory.md](memory.md)) |
| **Tenant offboarding.** Deletes all of a tenant's data except documents on legal hold. | `DELETE /v1/admin/tenants/{id}` |

## Retention and legal hold (storage limitation, Art. 5(1)(e))

- **Retention per data class** (`compliance.retention_days`): documents kept until deleted, feedback 365 days, responses 90, approvals 365, audit 2555 (about 7 years), episodic 180. Per-tenant overrides go in `compliance.tenant_retention_days`.
- **Enforcement.** The leader-elected retention worker enforces these limits. If it stops running, the `GenAIRetentionNotRunning` alert pages.
- **Memory decay and TTL.** Long-term memory has its own decay and TTL limits (`configs/memory.yaml`).
- **Legal hold.** A hold applies per tenant (`tenants.<id>.legal_hold`) or per document (`PUT /v1/documents/{id}/legal-hold`). Held data is skipped by retention, deletion and offboarding.

## Integrity and accountability

- **Hash-chained audit log.** Every entry hashes the one before it. `GET /v1/admin/audit/verify` recomputes the chain, so tampering or deleted rows can be detected. Audit entries record categories and IDs, never offending content.
- **Recorded events:** privacy actions, approvals (who requested, who decided), guardrail blocks, prompt publishes and rollbacks, reindexing, retention runs, and agent outcomes.
- **Versioning.** Prompts, eval datasets and config snapshots are immutable and versioned. Every answer records the `prompt_refs` it used, and every eval run records its dataset versions, prompt hashes, config snapshot and git SHA.

## Data minimisation and confidentiality

- **PII guardrails** run at input, context, output, ingest and tool stages. PII can be flagged, redacted or blocked. A per-request PII vault swaps values for placeholders before the model sees them and restores them in the response. The vault is never persisted or logged.
- **Log redaction.** Logs redact secrets, bearer tokens and emails by default (`redaction.*`).
- **Memory.** Memory never stores secrets or prompt injections, and redacts inferred PII by default.
- **Provider allowlist.** A per-tenant processor allowlist (`tenants.<id>.allowed_providers`) applies to fallback routing too, so an outage never sends a tenant's data to a processor it has not approved. If no allowed tier exists, the request is refused.
- **Secrets.** Secrets are injected through environment variables from your secret manager and held as `SecretStr` in settings. There are no secrets in images or manifests.

## Security controls (supporting evidence for SOC 2 CC6/CC7, ISO 27001 Annex A)

- **Authentication.** Production requires OIDC/JWT; header identity is refused unless explicitly enabled.
- **Authorization.** Role-based access for admin, privacy officer and eval operator. Tools have per-tool permissions, call caps and risk levels, plus human approval with four-eyes review.
- **HTTP hardening.** Strict CSP, HSTS, body-size limits, host allowlist, CORS allowlist, generic 500 responses, and docs disabled in production.
- **Workload hardening.** Containers run non-root with a read-only root filesystem, all Linux capabilities dropped and seccomp enabled. Namespaces enforce Pod Security "restricted". NetworkPolicies deny by default.
- **Supply chain.** CI runs a dependency CVE audit, CodeQL, secret scanning, and Trivy image and IaC scans. Images are signed with cosign and ship with SBOM and provenance.
- **Monitoring.** Alerts cover guardrail spikes, detector errors, injection found during ingest, and tool-denial bursts.

## AI-specific controls (EU AI Act, NIST AI RMF)

- **Guardrails** cover prompts, retrieved context, tool arguments and results, and outputs. They detect injection, leakage, exfiltration, topic scope, tone/style violations, invisible text and secrets. Spotlighting and a canary token detect system-prompt leakage.
- **Human oversight.** Risky tools pause for approval, and runs resume only after a person decides.
- **Evaluation and quality.** A versioned eval suite gates CI on thresholds and on regressions against the last passing run. User feedback is captured per response.

## Known gaps (to close for your regime)

- **`data_region`** is recorded per tenant but **not enforced**. Region pinning must come from deployment topology (a cluster and database per region) or a routing layer.
- **Encryption at rest** is delegated to your database, Redis and disk providers. Enable it there.
- **Backups.** Erasure does not reach backups. Document how long backups are kept and how restores re-apply erasures.
- **Third-party processors** (LLM vendors, tracing SaaS) need DPAs, and zero-retention settings where offered. The allowlist enforces your choices but does not make them.
- **Optional detectors.** Presidio (ML PII detection), external moderation, Docling and Neo4j are optional adapters. Their live vendor calls are marked `TODO(live-adapter)` and are not covered by tests.
- **Formal compliance work.** DPIA, records of processing, incident response, access reviews and pen-testing are organisational work that this code does not perform.
