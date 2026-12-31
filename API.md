# API and integration reference

This project is a Streamlit application with a separate, versioned FastAPI
integration service. The browser UI remains the primary product surface, while
trusted clients can use the API with an `X-API-Key` header. Streamlit's root page
uses its internal WebSocket protocol, so external clients should not treat the
HTML page as a REST contract.

Start the API locally in a second process:

```bash
python -m scripts.api_server
```

The default API address is `http://127.0.0.1:8000`.

## Operational HTTP endpoints

### `GET /_stcore/health`

The built-in Streamlit health endpoint returns HTTP `200` with the plain-text body
`ok` when the web process is alive. It does not prove that PostgreSQL, R2, Redis,
Gemini, or OIDC are configured. Use the readiness command for dependency checks:

```bash
python -m scripts.healthcheck
```

### `GET /api/v1/health`

Returns `{"status":"ok","version":"v1"}` and does not require an API key.
Use it as the API service health check.

### `GET /`

Returns the Streamlit application shell. Use `scripts.deployment_smoke_test` for
the supported HTTP smoke check rather than parsing the page manually:

```bash
python -m scripts.deployment_smoke_test --url https://your-app.example.com
```

## REST API v1

All endpoints below except `/api/v1/health` require `X-API-Key`:

```http
X-API-Key: YOUR_CONFIGURED_API_KEY
```

API keys are configured through `API_KEYS_JSON`. Each key maps to a username,
workspace ID, and role. The key determines the workspace; clients cannot switch
workspace by changing a request parameter. Every request is rate-limited by key.
For production key rotation, use the hashed lifecycle store:

```bash
python -m scripts.manage_api_keys create --username api-user --workspace-id api-user --role viewer --expires-days 90
python -m scripts.manage_api_keys list
python -m scripts.manage_api_keys revoke key_12345678
python -m scripts.manage_api_keys rotate key_12345678 --expires-days 90
```

The raw key is printed only during creation/rotation; the store keeps only its
SHA-256 digest and records expiry, revocation, and last-use timestamps.
Keys carry least-privilege scopes: `documents:read`, `documents:write`,
`jobs:read`, `jobs:control`, `ai:use`, and `admin:keys`. Pass `--scope` multiple
times when creating a key to restrict its permissions; role defaults apply when
no scope is supplied.

### `GET /api/v1/me`

Returns the authenticated username, workspace ID, role, and API version.

### `GET /api/v1/collections`

Lists collections visible to the API key's workspace.

### `GET /api/v1/collections/{collection}/documents?offset=0&limit=100`

Returns a bounded file-level document inventory with file name, type, chunk count,
and a short preview. It includes `total`, `offset`, `limit`, and `has_more` for
pagination. Optional filters include `file_type`, `filename_contains`, `category`,
`tag`, `date_from`, `date_to`, and `sort_order`. It does not return another
workspace's data.

Use `POST /api/v1/collections/{collection}/documents/{file_name}/legal-hold` to
protect a file from deletion, and the matching `DELETE` endpoint to release the
hold. Legal holds are stored in file metadata and are respected by UI batch
deletion as well as individual deletion.

### `POST /api/v1/collections/{collection}/documents/upload`

Uploads one or more documents as `multipart/form-data` and queues extraction,
OCR, embeddings, and indexing in the existing RQ worker. Supported file types are
PDF, JPG/JPEG/PNG, DOCX, TXT, CSV, XLSX, and PPTX.

Form fields:

- `files`: one or more files
- `ai_provider`: `Gemini Cloud` or `Ollama Offline`
- `ollama_embedding_model`: optional Ollama embedding model
- `layout_aware_ocr`: optional boolean

The endpoint validates size and type, skips duplicate content, enforces workspace
quotas, stages originals in R2, and returns `202 Accepted` with a `job_id`. It
returns `503` instead of silently falling back when Redis, PostgreSQL, or R2 is
not configured.
Clients should send an `Idempotency-Key` header when a request may be retried.
The same key and payload returns the original response without creating another
job; reusing a key with a different payload returns `409 Conflict`.

Uploads are scanned before object-storage staging. Executable signatures and
invalid PDF, image, or Office magic bytes are rejected with `422`. Set
`REQUIRE_MALWARE_SCAN=true` in production and add a managed antivirus or ClamAV
layer for defence in depth.

AI requests support provider failover with `AI_PROVIDER_FALLBACK` (for example,
`Ollama Offline`) and a circuit breaker controlled by
`AI_PROVIDER_FAILURE_THRESHOLD` and `AI_PROVIDER_COOLDOWN_SECONDS`. A fallback
is attempted only after the primary operation raises an error.

AI context is protected by `AI_MAX_CONTEXT_CHARS` and `AI_MAX_INPUT_TOKENS`.
`AI_MAX_ESTIMATED_COST_USD` can enforce a per-request estimated cost ceiling
when Gemini input/output rates are configured.

Repeated search requests use a bounded, workspace-scoped in-process TTL cache.
Tune `API_RESPONSE_CACHE_TTL_SECONDS` and `API_RESPONSE_CACHE_MAX_ENTRIES`, or
set the TTL to `0` to disable expiration.

Admin-scoped keys can call `GET /api/v1/metrics` for low-cardinality API
counters. Set `METRICS_STORE_FILE` to a durable shared path when running more
than one web or worker process.

Admin-scoped keys can call `GET /api/v1/sso/status` to validate enterprise OIDC
or SAML configuration. The application keeps assertion validation with the
configured identity provider and reports missing deployment values without
exposing secrets.

For large files, use the resumable flow:

1. `POST /api/v1/collections/{collection}/uploads/resumable` with `file_name`,
   `total_size`, optional `checksum_sha256`, and chunk settings.
2. `PUT /api/v1/uploads/resumable/{session_id}/chunks/{index}` with each raw
   binary chunk body. Chunks can be retried or sent out of order.
3. `POST /api/v1/uploads/resumable/{session_id}/complete` after all chunks are
   acknowledged.
4. `DELETE /api/v1/uploads/resumable/{session_id}` to abort an unfinished upload.

The server verifies chunk sizes, the final byte count, workspace ownership, and
the optional SHA-256 checksum before staging the file in the same background job
queue.

```json
{
  "workspace_id": "alice",
  "collection": "research",
  "status": "queued",
  "job_id": "rq-job-id",
  "accepted_files": ["contract.pdf"],
  "duplicate_files": {},
  "message": "Files accepted and queued for background processing."
}
```

### Job control

- `GET /api/v1/jobs/{job_id}` returns progress, status, collection, result, and a
  bounded error message. Job ownership is checked against the API key workspace.
- `POST /api/v1/jobs/{job_id}/retry` requeues failed jobs only.
- `POST /api/v1/jobs/{job_id}/cancel` cancels queued or active jobs only.

### `POST /api/v1/search`

Searches the selected collection with the app's hybrid retrieval. Set `scope` to
`workspace` to search all indexed collections owned by the API key's workspace.

```json
{
  "collection": "research",
  "query": "contract renewal deadline",
  "limit": 8,
  "scope": "collection",
  "filters": {}
}
```

The response contains `results` with source file, chunk/page metadata, content
snippets, scores, and a citation label.

Search accepts typed advanced filters for file type, filename, category, tag, date
range, size range, OCR confidence, connector source, and sort order. These can be
sent as top-level request fields or inside the `filters` object.

### `POST /api/v1/summaries`

Generates an AI summary using the configured Gemini or Ollama provider. Body:

```json
{
  "collection": "research",
  "instruction": "Summarize the obligations and deadlines.",
  "topic": "renewal",
  "length": "medium",
  "scope": "collection"
}
```

### `POST /api/v1/chat`

Answers a question over indexed documents and returns source citations:

```json
{
  "collection": "research",
  "question": "When is the renewal notice due?",
  "scope": "collection"
}
```

The summary and chat endpoints return HTTP `503` when no AI provider or indexed
documents are available. They do not invent a successful response when the model
cannot run.

Interactive Swagger and the generated OpenAPI schema are available at `/docs`,
`/redoc`, and `/openapi.json` on the API service.

## Python service APIs

The reusable service modules are the stable integration surface for internal
workers and trusted deployment tooling. They are not anonymous network endpoints.
Call them only from the application runtime or a trusted process with the same
workspace and secret configuration.

### OAuth connectors

Module: `chat_with_docs.connectors`

```python
from chat_with_docs.connectors import (
    build_authorization_url,
    exchange_oauth_code,
    refresh_oauth_token,
    sync_oauth_connector,
)

authorization_url = build_authorization_url(
    "google_drive", redirect_uri, state, code_challenge
)
token = exchange_oauth_code("google_drive", code, redirect_uri, code_verifier)
token = refresh_oauth_token("google_drive", token["refresh_token"])
report = sync_oauth_connector(
    "google_drive", token["access_token"], workspace_id, "drive-docs", since=""
)
```

Supported providers are `google_drive`, `dropbox`, and `onedrive`. Connector
reports contain `accepted` readable files and `rejected` files with a reason;
provider permissions are checked before indexing.

### Background connector scheduler

The scheduler reads enabled per-workspace schedules and encrypted connector
tokens, refreshes tokens when possible, and performs delta syncs:

```bash
python -m scripts.run_connector_scheduler --once
python -m scripts.run_connector_scheduler --loop-seconds 60
```

Set `CONNECTOR_TOKEN_ENCRYPTION_KEY` on both the web and scheduler processes. Raw
OAuth access or refresh tokens are never written to `connector_tokens.json`.

### Secure share links

Module: `chat_with_docs.share_links`

```python
from chat_with_docs.share_links import (
    create_share_link,
    resolve_share_token,
    record_share_access,
    revoke_share_link,
)

link = create_share_link(
    "share_links.json",
    workspace_id="alice",
    collection_name="contracts",
    file_name="contract.pdf",
    documents_path="workspaces/alice/collections/contracts/documents.json",
    expires_in_minutes=60,
    permission="view",  # or "download"
    base_url="https://your-app.example.com/",
)
record = resolve_share_token("share_links.json", link["token"])
record_share_access("share_links.json", record["share_id"], action="view")
revoke_share_link("share_links.json", record["share_id"])
```

Only a SHA-256 token digest is persisted. Links expire, can be revoked, and keep
access counts and a bounded access log. A `download` permission must be checked by
the caller before offering a file download.

### Uptime monitoring

```bash
python -m scripts.uptime_monitor \
  --url https://your-app.example.com/_stcore/health \
  --webhook https://your-webhook.example/endpoint
```

The monitor stores only the last probe state, suppresses repeated outage alerts,
and emits a recovery event after a successful probe. Application exceptions are
sent to Sentry when `SENTRY_DSN` is configured.

## Authentication and action links

Local accounts use the Streamlit UI and SQLite-backed PBKDF2 password hashes.
OIDC sign-in is configured through Streamlit `secrets.toml`. When SMTP is
configured, local email accounts receive links with these query parameters:

- `/?verify_email=<one-time-token>` verifies a new account.
- `/?reset_token=<one-time-token>` opens the password reset form.

Verification and reset tokens are hashed at rest and expire. Password reset
requests intentionally return the same message whether an account exists, which
prevents account enumeration. Auth0/OIDC passwords are managed by the identity
provider, not by this application.

## Environment contract

Required only for the selected deployment features:

| Variable | Purpose |
| --- | --- |
| `GOOGLE_API_KEY` | Gemini Cloud embeddings and chat |
| `OLLAMA_HOST` | Optional Ollama Offline mode |
| `DATABASE_URL` | PostgreSQL durable storage |
| `DURABLE_STORAGE_MODE` | `local`, `dual-write`, or `postgres` |
| `REDIS_URL` | RQ background document jobs |
| `CONNECTOR_TOKEN_ENCRYPTION_KEY` | Fernet key for background OAuth tokens |
| `SMTP_HOST`, `SMTP_FROM` | Email verification and password reset delivery |
| `APP_BASE_URL` | Base URL used in email and share links |
| `SENTRY_DSN` | Optional exception monitoring |
| `UPTIME_URL` | Health URL for the uptime CLI/workflow |
| `UPTIME_ALERT_WEBHOOK` | Optional outage/recovery webhook |
| `API_MAX_UPLOAD_FILES` | Maximum multipart files accepted per upload request |

See [.env.example](.env.example) and [DEPLOYMENT.md](DEPLOYMENT.md) for the full
configuration and production deployment instructions.

## Compatibility policy

The supported REST contract is explicitly versioned under `/api/v1`. Future
breaking changes should use `/api/v2`; existing v1 request and response shapes
should remain compatible throughout their support window. API keys should be long,
unique per client, rotated through deployment secrets, and never committed.
