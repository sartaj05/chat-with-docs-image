# Production Roadmap

This roadmap moves Chat With Docs Image from a strong Streamlit MVP to a production document platform. The current application already supports upload, OCR, extraction, hybrid retrieval, summaries, Q&A, comparison, exports, collections, local accounts, OIDC, and safe imports.

The next work is deliberately staged. Each phase should be implemented, tested, and committed separately.

## Target production architecture

```text
Render Web Service
  Streamlit application
       |
       +-- Auth0 OIDC
       +-- Render PostgreSQL + pgvector
       +-- Cloudflare R2 document and export storage
       +-- Render Key Value / Redis queue
       +-- Sentry error monitoring

Render Background Worker
  RQ jobs for OCR, extraction, embeddings, indexing, and retries
```

## Current baseline

Completed foundation work:

- Streamlit OIDC dependency and unnamed `[auth]` login configuration.
- OIDC-aware logout using `st.logout()`.
- Separate project and deployment documentation.
- Upload, ZIP import, PDF page, and processing-time safety limits.
- Local workspace isolation and FAISS reconstruction safety.
- Automated compilation and pytest coverage.

Current limitations:

- Users and chat history are stored in local SQLite and JSON files.
- Collections and FAISS indexes are stored on the local filesystem.
- File processing uses the Streamlit request cycle by default; the RQ path is available when production queue, database, and object storage are configured.
- Local fallback roles and production PostgreSQL workspace memberships are available; password recovery and MFA remain provider-managed through Auth0.
- External Gemini and Ollama tests are opt-in.
- Deployment smoke testing and strict staging preflight are available through
  `scripts/deployment_smoke_test.py` and `scripts/staging_validation.py`.
- Local/basic mode now persists document versions, detects duplicate uploads,
  saves searches and source bookmarks, stores comparison history, and verifies
  generated ZIP backups.
- Launch-hardening probes now cover R2 round trips, Redis worker success/failure,
  bounded load testing, rollback URL verification, rate limiting, browser security
  metadata, monitoring thresholds, and a public launch checklist.

## Phase 0: deployment completion

Goal: make the current MVP deployable and testable without changing its storage model.

Tasks:

- Push the authentication and deployment commits to GitHub.
- Configure the deployed OAuth callback URL.
- Configure `GOOGLE_API_KEY` and OIDC secrets in the host secret manager.
- Verify OIDC sign-in and logout on the deployed URL.
- Run the deployment smoke test in [DEPLOYMENT.md](DEPLOYMENT.md).

Exit criteria:

- No Authlib or OIDC configuration error.
- A user can sign in, upload a small document, index it, ask a question, export results, and log out.
- The storage limitations of the selected host are documented to testers.

## Phase 1: security and account lifecycle

Goal: replace the current basic account lifecycle with production-grade identity and authorization.

Status: Auth0/OIDC subjects are provisioned as durable identities, first login creates an owner workspace, members can switch workspaces, and owner/admin users can add members and assign editor/viewer/admin roles. Provider-managed password recovery and MFA configuration remain deployment tasks.

Code changes:

- Use Auth0 as the production identity provider through Streamlit OIDC.
- Add application user records keyed by the Auth0 subject claim.
- Add workspace memberships and roles: `owner`, `admin`, `editor`, `viewer`.
- Enforce authorization for upload, delete, import, export, sharing, and administration actions.
- Add session-expiry checks and a clear reauthentication path.
- Add login rate limiting and temporary lockout for any remaining local-login path.
- Add audit events for login, upload, processing, delete, import, export, sharing, and role changes.
- Add password reset and MFA through Auth0 rather than building password recovery inside Streamlit.

Exit criteria:

- Every protected action checks workspace membership and role.
- Viewer users cannot modify collections.
- Audit records identify actor, action, workspace, target, timestamp, and outcome.
- Account recovery and MFA are handled by the identity provider.

## Phase 2: durable storage

Goal: remove production data from local SQLite, JSON, and FAISS files.

Status: storage adapter, migration, and lifecycle phase implemented. The application now has optional PostgreSQL and Cloudflare R2 adapters, configurable `local`, `dual-write`, and `postgres` modes, ordered SQL migrations, a fixed-dimension `pgvector` column and HNSW cosine index, PostgreSQL document metadata/vector/chat/audit tables, durable workspace feature tables, durable collection deletion, retention cleanup, R2 orphan cleanup, original-upload and export object storage hooks, local fallback behavior, and local ZIP backup verification. The remaining work is the production migration cutover, live backup/restore testing, and live multi-instance validation.

Code changes:

- Add a PostgreSQL data-access layer with versioned migrations and a deployment migration command.
- Store users, workspaces, memberships, collections, documents, chat history, jobs, feedback, and audit events in PostgreSQL.
- Enable `pgvector` and store document chunk embeddings in PostgreSQL.
- Pin `VECTOR_DIMENSIONS` across the database column, Gemini embedding requests, and vector-search validation.
- Add Cloudflare R2 storage for source files, generated exports, and optional rendered previews.
- Store object keys and checksums in PostgreSQL; do not store large binary files in the database.
- Add retention, deletion, and orphan-object cleanup jobs.
- Keep a local filesystem adapter for development and offline Ollama mode.

Suggested core tables:

```text
users
workspaces
workspace_members
collections
documents
document_chunks
processing_jobs
chat_threads
chat_messages
answer_feedback
audit_events
```

Exit criteria:

- Restarting the web service does not lose user data.
- Multiple web or worker instances can access the same data.
- A deleted document removes its database rows, vector chunks, and R2 objects according to retention policy.
- Existing local collections have a tested import/migration path.

## Phase 3: background document processing

Goal: move expensive OCR, extraction, embedding, and indexing out of Streamlit requests.

Status: RQ queue integration, Render worker entrypoint, R2-backed staging, job progress, automatic retry configuration, manual retry UI, strict staging preflight, and live-capable success/failure probes are implemented. Production validation still requires provisioning Render Key Value, running the worker against the deployed PostgreSQL/R2 services, and testing failure/retry behavior with representative documents.

Code changes:

- Add `redis` and `rq` dependencies.
- Add a `scripts/worker.py` entrypoint for Render Background Worker.
- Add job states: `queued`, `processing`, `completed`, `failed`, and `cancelled`.
- Enqueue one durable job per upload or collection operation.
- Make jobs idempotent so retries cannot duplicate chunks or files.
- Add retry policies for transient OCR, storage, and Gemini failures.
- Store progress and error messages in `processing_jobs`.
- Show progress, failure details, and a retry action in the Streamlit UI.

Exit criteria:

- Large uploads do not block the Streamlit request.
- A worker restart does not silently lose queued work.
- Failed jobs can be retried safely.
- The UI shows the same job status after a browser refresh.

## Phase 4: RAG quality and feedback

Goal: measure and improve answer quality instead of relying only on manual testing.

Status: Helpful / Not helpful feedback, durable feedback storage, citation reference and lexical-support checks, untrusted-document prompt guards, and a versioned evaluation dataset with an offline scoring command are implemented. Provider-backed evaluation runs and larger production datasets remain follow-up work.

Code changes:

- Add Helpful, Not helpful, and Incorrect citation feedback controls.
- Save feedback with the question, answer, citations, model, and retrieval settings.
- Add citation validation against retrieved chunks.
- Treat document content as untrusted input and add prompt-injection defenses.
- Add a versioned evaluation dataset with expected answers and source chunks.
- Add an evaluation command for retrieval recall, citation precision, groundedness, relevance, and latency.
- Track model and embedding versions for reproducibility.

Exit criteria:

- A benchmark runs in CI or a repeatable release job.
- Regressions in retrieval or citation quality are visible before deployment.
- Users can report an incorrect answer or citation from the UI.

## Phase 5: operations and usage controls

Goal: operate the service safely and understand cost, performance, and failures.

Status: Optional Sentry initialization, structured JSON logs, retrieval/worker/AI latency metrics, Gemini token and configurable cost telemetry, durable model-usage records, dependency readiness checks, workspace quotas, and a scheduled lifecycle cleanup command are implemented. Production alert rules and backup verification remain follow-up work.

Code changes:

- Add Sentry to the web service and background worker.
- Add structured logs with request ID, workspace ID, user ID, job ID, and outcome.
- Track upload size, processing duration, queue time, retrieval latency, model latency, and failure rate.
- Track Gemini token usage and estimated cost where provider metadata is available.
- Add per-workspace quotas for storage, documents, pages, jobs, and AI usage; per-user billing limits remain a later refinement.
- Add health and readiness checks for PostgreSQL, Redis, R2, and the AI provider.
- Add backup verification and restore testing.

Exit criteria:

- An operator can identify a failed job from logs and Sentry.
- Quota violations are clear to users and do not crash the app.
- Database and object-storage backups are tested, not only configured.

## Phase 6: user-facing collaboration features

Goal: make the assistant useful for teams and repeated document workflows.

Status: local/basic document version history with restore, duplicate upload detection,
saved searches, source bookmarks, and persistent comparison history are implemented.
PostgreSQL synchronization for these records is implemented through migration 003;
multi-instance production validation remains follow-up work.

Code changes:

- Add document version history and persistent document comparison.
- Add duplicate detection using checksum and normalized-content fingerprints.
- Add saved searches, bookmarks, and pinned sources.
- Add workspace sharing, comments, and activity history.
- Add connector jobs for Google Drive, SharePoint, Dropbox, Notion, or email repositories.
- Add connector sync status and permission-aware indexing.

Exit criteria:

- Users can understand which version produced an answer.
- Duplicate uploads do not create duplicate indexing work.
- Shared content respects source permissions.
- Connector failures are visible and retryable.

## Commit sequence

Implement one phase per commit or small commit group:

```text
feat: add production roles and audit events
feat: add PostgreSQL and R2 storage adapters
feat: add RQ ingestion worker and job status
feat: add RAG feedback and evaluation suite
feat: add Sentry monitoring and usage quotas
feat: add document versions and workspace collaboration
```

## Environment variables by phase

```text
# Phase 0 and current MVP
GOOGLE_API_KEY
APP_DATA_DIR

# Phase 1
OIDC / Auth0 secrets through the host secret manager

# Phase 2
DATABASE_URL
R2_ENDPOINT_URL
R2_ACCESS_KEY_ID
R2_SECRET_ACCESS_KEY
R2_BUCKET_NAME

# Phase 3
REDIS_URL

# Phase 5
SENTRY_DSN
```

Secrets must be configured in the hosting provider and must never be committed to Git.

## Recommended implementation order

```text
Deployment completion
  -> Security and account lifecycle
  -> Durable PostgreSQL/R2 storage
  -> Background RQ processing
  -> RAG evaluation and feedback
  -> Sentry, metrics, and quotas
  -> Collaboration and connectors
```

Do not begin a React/FastAPI rewrite or add many connectors until the storage model, job lifecycle, permissions, and evaluation suite are stable.
