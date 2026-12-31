# Deployment Guide

This guide covers deployment, authentication, secrets, persistence, and launch verification for Chat With Docs Image.

For the complete staged implementation plan, see [ROADMAP.md](ROADMAP.md).

## Streamlit Community Cloud

The current test deployment uses Streamlit Community Cloud.

### 1. Prepare the repository

Push the repository to GitHub and confirm that the application entrypoint is `app.py`. The dependency file must include:

```text
streamlit[auth]>=1.66.0
```

### 2. Configure Google OAuth

Create a Google OAuth web client and add both authorized redirect URIs:

```text
http://localhost:8501/oauth2callback
https://YOUR_APP_SUBDOMAIN.streamlit.app/oauth2callback
```

Replace `YOUR_APP_SUBDOMAIN` with the actual Streamlit app subdomain.

### 3. Configure Streamlit secrets

In the Streamlit app settings, open **Secrets** and paste the following TOML after replacing every placeholder:

```toml
GOOGLE_API_KEY = "your-google-gemini-api-key"

[auth]
redirect_uri = "https://YOUR_APP_SUBDOMAIN.streamlit.app/oauth2callback"
cookie_secret = "a-long-random-secret"
client_id = "your-google-oauth-client-id"
client_secret = "your-google-oauth-client-secret"
server_metadata_url = "https://accounts.google.com/.well-known/openid-configuration"
```

The application uses the unnamed `[auth]` provider and calls `st.login()`. Do not add a provider name unless the code and secrets are changed together.

For the Render Docker deployment, upload the same TOML as a secret file named
`secrets.toml`. Render makes Docker secret files available under `/etc/secrets`, and the
repository's `.streamlit/config.toml` is configured to load `/etc/secrets/secrets.toml`.
The Render web service also sets `REQUIRE_OIDC=true` and `ALLOW_LOCAL_AUTH=false`, so the
readiness check and the application will reject a missing OIDC configuration instead of
falling back to local accounts.

Never commit `.streamlit/secrets.toml`, API keys, OAuth client secrets, or cookie secrets. Use [.streamlit/secrets.toml.example](.streamlit/secrets.toml.example) only as a placeholder template.

### Auth0 workspace membership

For production, use Auth0 as the OIDC provider and set the provider metadata URL to:

    https://YOUR_AUTH0_DOMAIN/.well-known/openid-configuration

The application stores the OIDC subject claim as a durable identity in PostgreSQL. The first sign-in provisions an owner workspace. Owners and admins can add another Auth0 subject to the active workspace and assign admin, editor, or viewer access. Members can switch between workspaces available to their identity.

Password recovery and MFA should be enabled in Auth0. The Streamlit application does not store or reset Auth0 passwords.

### 4. Redeploy and verify

Save the secrets, then reboot or redeploy the app. Confirm that:

- The app loads without an Authlib error.
- **Sign in with configured OIDC** redirects to Google.
- Returning from Google signs the user into an isolated workspace.
- **Log out** returns to the sign-in screen.

Streamlit's authentication setup requires the auth extra and the deployed callback URL must be registered with the identity provider. See the [Streamlit Google authentication guide](https://docs.streamlit.io/develop/tutorials/authentication/google).

## Storage and production deployment

The application stores SQLite, JSON, FAISS indexes, backups, and workspaces under `APP_DATA_DIR`.

Streamlit Community Cloud is suitable for testing, but runtime-generated files are not guaranteed to persist across sessions or restarts. Export collections before rebooting while testing. For public production use, move user data to durable database/object storage, or deploy the Docker configuration on a host with persistent storage.

The included [render.yaml](render.yaml) and [Dockerfile](Dockerfile) use `/app/data` as the persistent data directory. Configure `GOOGLE_API_KEY` and Streamlit authentication secrets through the hosting provider's secret management instead of committing them.

For the durable-storage phase, configure these Render environment variables:

```text
DURABLE_STORAGE_MODE=postgres
DATABASE_URL=the-Render-PostgreSQL-connection-string
VECTOR_DIMENSIONS=3072
R2_ENDPOINT_URL=https://ACCOUNT_ID.r2.cloudflarestorage.com
R2_BUCKET_NAME=chat-with-docs
R2_ACCESS_KEY_ID=the-R2-access-key
R2_SECRET_ACCESS_KEY=the-R2-secret-key
R2_REGION=auto
```

The application supports `local`, `dual-write`, and `postgres` modes. `VECTOR_DIMENSIONS` is a database-wide contract: keep it equal to the output dimension of the configured embedding model. The default `3072` matches Gemini's full-size embedding output. Use a different value only when every stored vector is generated with that same dimension.

### Database migrations

PostgreSQL schema changes are versioned under [migrations](migrations). Render runs the migration command before starting the web service through `render.yaml`:

    python -m scripts.migrate

To run it manually against a staging or production database:

    DURABLE_STORAGE_MODE=postgres DATABASE_URL=... VECTOR_DIMENSIONS=3072 python -m scripts.migrate

Migration `002_fixed_vector_dimensions.sql` checks existing vectors before changing the column and creating the HNSW cosine index. If it reports a dimension mismatch, stop the deploy and re-embed that collection with the selected model; do not bypass the check or mix embedding models in one vector index.

Use `dual-write` during migration validation; switch to `postgres` only after the PostgreSQL migrations and collection migration have been tested.

## Background processing on Render

The repository now includes an RQ worker path for OCR, extraction, embeddings, and indexing. It is enabled only when all three services are configured:

- Render PostgreSQL with pgvector
- Cloudflare R2
- Render Key Value (Redis-compatible)

The included render.yaml defines the Streamlit web service, the FastAPI API web
service, the chat-with-docs-worker background worker, and the
chat-with-docs-queue Key Value instance. The worker starts with:

    python -m scripts.worker

If you provision services manually, set the internal Key Value connection URL as REDIS_URL on both the web service and worker. Use the same RQ_QUEUE_NAME value on both services. Set DURABLE_STORAGE_MODE=postgres for both services before enabling queued uploads.

When REDIS_URL is empty, the app keeps the synchronous processing path for local development. When it is set but PostgreSQL or R2 is incomplete, the app blocks the upload and reports the missing production dependency instead of silently losing the job.

The worker retries failed jobs according to RQ_MAX_RETRIES (default 2). The Upload Center shows queued, processing, completed, and failed states and provides a retry action for failed jobs.

### Background connector scheduler

OAuth connector schedules are processed by a separate worker command, so sync does
not depend on a browser tab being open. Set `CONNECTOR_TOKEN_ENCRYPTION_KEY` on
both the web service and scheduler worker. Generate it once with:

    python -c "from cryptography.fernet import Fernet; print(Fernet.generate_key().decode())"

The web service encrypts provider tokens in each workspace's `connector_tokens.json`.
Run one pass from cron or Render Cron:

    python -m scripts.run_connector_scheduler --once

For a long-running background worker, use:

    python -m scripts.run_connector_scheduler --loop-seconds 60

The scheduler refreshes expired OAuth tokens when a refresh token is available,
syncs only files changed since the last successful run, and records a per-workspace
schedule cursor. Keep the encryption key stable; rotating it requires reconnecting
the affected providers.

Render background workers are long-running queue consumers; the worker and web service should be deployed in the same region as the Key Value instance so they can use its internal connection URL. See the [Render Blueprint reference](https://render.com/docs/blueprint-spec), [background worker guide](https://render.com/docs/background-workers), and [Key Value guide](https://render.com/docs/key-value).

## Monitoring and usage telemetry

Sentry is optional and is enabled when SENTRY_DSN is configured. Configure the same SENTRY_DSN on the web service and background worker, with a different APP_RELEASE value for each service if you want them separated in Sentry.

The application emits structured JSON logs to stdout and records:

- retrieval and document-processing latency
- Gemini chat and embedding latency
- Gemini input, output, and total token counts when returned by the provider
- estimated Gemini cost when GEMINI_INPUT_USD_PER_1M and GEMINI_OUTPUT_USD_PER_1M are configured

Model usage is also written to the app_model_usage PostgreSQL table when durable storage is enabled. Cost values are estimates; set the rates from the provider pricing page and leave them at zero when cost estimation is not configured. Prompts, answers, API keys, and document context are redacted from custom structured logs.

### Uptime alerts

The `scripts.uptime_monitor` command probes the Streamlit health endpoint and can
send a generic JSON webhook on an outage and on recovery. It suppresses duplicate
outage alerts during the configured cooldown:

    python -m scripts.uptime_monitor --url https://YOUR_APP_URL/_stcore/health --webhook https://YOUR_WEBHOOK

The included `.github/workflows/uptime-monitor.yml` runs every 15 minutes. Add
`UPTIME_URL` and, optionally, `UPTIME_ALERT_WEBHOOK` as GitHub Actions secrets.
Sentry remains the error-monitoring system for application exceptions; configure
`SENTRY_DSN` on the web and worker services to receive stack traces and release
context.

## Readiness checks, quotas, and lifecycle cleanup

`/_stcore/health` confirms that the Streamlit process is running. The repository also includes a dependency readiness command for launch checks:

    python -m scripts.healthcheck

In PostgreSQL mode it verifies PostgreSQL/pgvector, R2, Redis, and—when `REQUIRE_GEMINI=true`—the Gemini key configuration. The background worker runs the same checks before consuming jobs and exits with the failed dependency names if it is not ready.

When `REQUIRE_OIDC=true`, the readiness command also verifies that Streamlit's `[auth]`
section contains `redirect_uri`, `cookie_secret`, `client_id`, `client_secret`, and
`server_metadata_url`. It does not print secret values.

Workspace quotas are enforced for durable uploads, indexed chunks, extracted pages, active jobs, and recorded monthly Gemini cost. New Gemini calls are blocked once the recorded monthly budget is exhausted. Configure these variables on the web service and worker; set an individual limit to `0` to disable it:

```text
QUOTA_STORAGE_MB=1024
QUOTA_DOCUMENT_CHUNKS=100000
QUOTA_PAGES=10000
QUOTA_ACTIVE_JOBS=10
QUOTA_GEMINI_USD_MONTH=25
```

Collection deletion removes PostgreSQL rows and tracked R2 source/export objects. Retention cleanup removes expired exports, terminal job records, old model-usage records, and old untracked R2 objects. Preview the next cleanup with:

    python -m scripts.lifecycle_cleanup --dry-run

Run the real cleanup daily using the included Render cron service or an equivalent scheduler. Configure retention with `RETENTION_EXPORT_DAYS`, `RETENTION_JOB_DAYS`, `RETENTION_USAGE_DAYS`, and `RETENTION_ORPHAN_DAYS`. Keep database and R2 backups enabled separately and test a restore before opening the service publicly.

For sensitive workloads, set `PII_MODE=scan` to annotate extracted chunks with
detected identifier types, or `PII_MODE=redact` to replace common email, phone,
SSN, and payment-card patterns before embeddings are created. Review this
policy with your compliance requirements before enabling it.

Scheduled workspace reports are stored in `scheduled_reports.json` and can be
run by a cron service with `python -m scripts.run_scheduled_reports`. Use
`--dry-run` to inspect due schedules without sending email; SMTP settings must
be configured before enabling delivery.

Connector providers can send signed event payloads to the included
`scripts.handle_connector_event` command. The HMAC-SHA256 signature is verified
before the matching schedule is marked due for a delta sync.

Run `python -m scripts.backup_restore_drill` to verify an R2 put/get/delete
round trip. The weekly GitHub Actions workflow runs the same drill when R2
secrets are configured and stores the JSON result as an artifact.

The manual `Staged deployment and rollback gate` workflow validates the build,
then runs the selected staging validation, canary smoke test, or production
current/rollback verification. Configure GitHub Environments and their secrets
before using the workflow; the production environment should require approval.

## Deployment smoke test

### FastAPI integration service

The included Render blueprint runs the API as a separate web service alongside
Streamlit. For local development, run:

    python -m scripts.api_server

Configure `API_KEYS_JSON` with one long random key per trusted client. The API
service exposes `/api/v1/health` for its health check and `/docs` for Swagger UI.
Keep the API key configuration identical to the workspace identity configuration
used by the deployment. The service uses the same `APP_DATA_DIR`, PostgreSQL,
R2, and AI provider settings as the Streamlit app.

The API is intentionally not mounted into Streamlit's internal WebSocket server;
deploy it as a separate process so API rate limits and worker scaling are explicit.
API document uploads additionally require `REDIS_URL`, PostgreSQL durable storage,
and complete R2 credentials. The API returns a job ID; monitor it with
`GET /api/v1/jobs/{job_id}` and use the retry/cancel job endpoints as needed.
To receive signed lifecycle callbacks, configure `JOB_WEBHOOK_URL` and
`JOB_WEBHOOK_SECRET` on the worker. Verify the `X-Chat-With-Docs-Signature` header
as `sha256=<HMAC-SHA256(secret, raw_request_body)>`; the event data contains no
document text or credentials. Failed deliveries retry up to `JOB_WEBHOOK_MAX_RETRIES`.

The repeatable HTTP portion can be run from a release machine:

```bash
python -m scripts.deployment_smoke_test --url https://YOUR_APP_URL
```

For the browser-based end-to-end flow, install the optional Playwright dependency
and Chromium, then provide a real test account:

```bash
python -m pip install -r requirements-e2e.txt
playwright install chromium
python -m scripts.deployment_e2e_test --url https://YOUR_APP_URL \
  --username smoke-user --password "$E2E_PASSWORD"
```

The E2E runner verifies login, upload/processing, document retrieval and chat,
answer export, and logout. It needs a configured AI provider and a test account;
it never creates or prints credentials.

For a strict staging dependency check, use `DURABLE_STORAGE_MODE=postgres` or
`dual-write` and run:

```bash
python -m scripts.staging_validation
```

This command does not enable degraded startup and exits non-zero until PostgreSQL/pgvector,
R2, Redis, Gemini, and OIDC are all configured and reachable.

Before launch, run the R2 backup round trip and Redis worker probes:

```bash
python -m scripts.r2_backup_restore_test
python -m scripts.queue_validation
python -m scripts.load_test --url https://YOUR_APP_URL/_stcore/health --requests 1000 --workers 50
```

Use `python -m scripts.rollback_verification` against the current and previous deployment URLs after every release.

Run this test with a small sample PDF or image after every deployment:

1. Open the deployed URL.
2. Sign in with OIDC.
3. Upload and process the sample document.
4. Generate a summary.
5. Ask a document question and verify source citations.
6. Download an export.
7. Log out and confirm that the sign-in page returns.
8. Reboot the app and verify the expected persistence behavior for the selected host.
9. Sign in with a second Auth0 account, add its subject from the Security & access panel, and verify the assigned role.
10. With the worker stack enabled, upload a larger sample and verify the job remains visible after a browser refresh.
11. Force a worker failure in a staging environment and verify automatic retry plus the manual retry action.
12. Configure SENTRY_DSN in staging and confirm one test error appears in the correct Sentry environment.
13. Confirm structured logs include latency and model-usage events without document text or credentials.

## Local validation before deployment

```bash
python -m compileall -q app.py chat_with_docs scripts
python -m pytest -q
```

The external Gemini test is opt-in and requires a valid API key:

```powershell
$env:RUN_EXTERNAL_TESTS = "1"
python -m pytest -q tests/test_external.py
```

The Ollama test requires a running local Ollama service and the required models.
