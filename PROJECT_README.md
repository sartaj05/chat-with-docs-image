# Chat With Docs Image

Chat With Docs Image is a secure document-intelligence workspace for uploading,
searching, comparing, summarizing, and chatting with PDF, image, DOCX, TXT,
Markdown, CSV, XLSX, and PPTX files.

It supports local development, Gemini Cloud, Ollama Offline, isolated workspaces,
OCR, citations, document versioning, background processing, and a versioned
FastAPI integration service.

## Product capabilities

- PDF/image OCR and document extraction
- AI summaries with configurable templates
- Document comparison and change diff
- Hybrid search across one or many collections
- Source highlighting, citations, and bookmarks
- AI chat over uploaded documents
- TXT, Markdown, DOCX, and PDF exports
- Local login, email verification, password reset, and isolated workspaces
- Gemini Cloud and Ollama Offline modes
- File tagging, categories, reindexing, and OCR quality review
- Demo mode with safe sample documents
- Scheduled OAuth connector synchronization for Google Drive, Dropbox, and OneDrive
- Expiring share links with permissions and access analytics
- Workspace notifications, activity feed, usage dashboard, and backups
- RQ background OCR/indexing with progress, retry, and cancellation
- API-key protected FastAPI v1 endpoints with OpenAPI documentation
- Sentry error monitoring and uptime webhook alerts

## Project structure

```text
app.py                         Streamlit web application
api.py                         FastAPI REST API
chat_with_docs/                Reusable application services
scripts/                       API server, workers, migrations, checks, and maintenance
tests/                         Automated test suite
migrations/                    PostgreSQL migrations
monitoring/                    Monitoring configuration and uptime probe
API.md                         API contract and integration reference
DEPLOYMENT.md                  Detailed deployment operations guide
PROJECT_README.md              This project handoff guide
```

## Local development

Create a virtual environment and install dependencies:

```powershell
python -m venv .venv
.venv\Scripts\activate
python -m pip install -r requirements.txt
```

Copy `.env.example` to `.env`, configure at least `GOOGLE_API_KEY` for Gemini or
set up Ollama for offline mode, then start the Streamlit application:

```powershell
streamlit run app.py
```

The optional FastAPI service runs separately:

```powershell
python -m scripts.api_server
```

FastAPI defaults to port `8000`; Streamlit defaults to port `8501`.

## Demo mode

After signing in, open **Demo mode** in the sidebar and select **Load sample
documents**. The app creates a `demo_workspace` collection with safe sample
documents. If an AI provider is not configured, the documents still load for
inspection and can be indexed after Gemini or Ollama is configured.

## API quick reference

The API uses an `X-API-Key` header configured through `API_KEYS_JSON`:

```text
API_KEYS_JSON={"long-random-key":{"username":"api-user","workspace_id":"api-user","role":"viewer"}}
```

Available endpoints:

```text
GET  /api/v1/health
GET  /api/v1/me
GET  /api/v1/collections
GET  /api/v1/collections/{collection}/documents
POST /api/v1/collections/{collection}/documents/upload
POST /api/v1/search
POST /api/v1/summaries
POST /api/v1/chat
GET  /api/v1/jobs/{job_id}
POST /api/v1/jobs/{job_id}/retry
POST /api/v1/jobs/{job_id}/cancel
```

Interactive API documentation is available at `/docs`; the OpenAPI schema is at
`/openapi.json`. Background API uploads require Redis, PostgreSQL durable storage,
and complete R2 credentials.

## Production deployment

Production requires these services:

- Streamlit web service
- FastAPI service using `python -m scripts.api_server`
- RQ document worker using `python -m scripts.worker`
- PostgreSQL with pgvector
- Cloudflare R2 or compatible object storage
- Redis/Render Key Value

Required production configuration includes:

```text
GOOGLE_API_KEY
DURABLE_STORAGE_MODE=postgres
DATABASE_URL
VECTOR_DIMENSIONS=3072
R2_ENDPOINT_URL
R2_BUCKET_NAME
R2_ACCESS_KEY_ID
R2_SECRET_ACCESS_KEY
REDIS_URL
REQUIRE_R2=true
REQUIRE_REDIS=true
REQUIRE_GEMINI=true
REQUIRE_OIDC=true
ALLOW_LOCAL_AUTH=false
API_KEYS_JSON
```

For email verification and password reset, configure the SMTP variables and
`APP_BASE_URL`. For connector background sync, configure a stable
`CONNECTOR_TOKEN_ENCRYPTION_KEY` on the web service and scheduler worker.

Run migrations and deployment checks before launch:

```bash
python -m scripts.migrate
python -m scripts.healthcheck
python -m scripts.deployment_smoke_test --url https://your-app.example.com
python -m scripts.uptime_monitor --url https://your-app.example.com/_stcore/health
```

See [DEPLOYMENT.md](DEPLOYMENT.md) for Render configuration, OIDC secrets,
storage, worker, monitoring, backup, and rollback procedures.

## Testing

Run the full automated suite:

```powershell
python -m pytest -q
python -m compileall -q app.py api.py chat_with_docs scripts monitoring
```

Current validation result: **105 passed, 2 skipped**. The skipped tests are
optional external-provider checks that require live Gemini or Ollama services.

## Security notes

- Never commit `.env`, API keys, OAuth secrets, SMTP passwords, or OIDC secrets.
- API keys select the workspace and are rate-limited per key.
- Background OAuth tokens are encrypted with Fernet before persistence.
- Password reset requests use generic responses to prevent account enumeration.
- Share links are hashed, expiring, revocable, and permission-aware.
- Production should use OIDC instead of local authentication.

## Accessibility

The UI includes visible keyboard focus rings, reduced-motion support, forced-
colors support, and touch-friendly control sizing. Test keyboard navigation and
screen-reader labels in the target browser before claiming formal WCAG
conformance for a deployment.

## Launch status

The project is feature-complete for the current launch scope. The remaining work
before a public production launch is deployment configuration and verification:
provision the production services, add secrets, run migrations, execute smoke/E2E
checks, and confirm monitoring alerts.

For the complete API contract, see [API.md](API.md). For operational deployment
details, see [DEPLOYMENT.md](DEPLOYMENT.md).
