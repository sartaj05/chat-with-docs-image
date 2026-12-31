# API and integration reference

This project is a Streamlit application. The browser UI is the primary product
surface; it does not currently expose a public REST CRUD API. Streamlit's root
page uses its internal WebSocket protocol, so external clients should not treat
the HTML page as a stable REST contract.

## Operational HTTP endpoints

### `GET /_stcore/health`

The built-in Streamlit health endpoint returns HTTP `200` with the plain-text body
`ok` when the web process is alive. It does not prove that PostgreSQL, R2, Redis,
Gemini, or OIDC are configured. Use the readiness command for dependency checks:

```bash
python -m scripts.healthcheck
```

### `GET /`

Returns the Streamlit application shell. Use `scripts.deployment_smoke_test` for
the supported HTTP smoke check rather than parsing the page manually:

```bash
python -m scripts.deployment_smoke_test --url https://your-app.example.com
```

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

See [.env.example](.env.example) and [DEPLOYMENT.md](DEPLOYMENT.md) for the full
configuration and production deployment instructions.

## Compatibility policy

The current supported integration contract is the health endpoint, the documented
CLI commands, and the trusted Python service modules above. A future public REST
API should add explicit versioning, request authentication, workspace authorization,
pagination, rate limits, and an OpenAPI schema before being exposed to third-party
clients.
