# Chat With Docs Image

Local Streamlit document assistant with document comparison, OCR, multi-collection hybrid retrieval, source navigation, file management, chat export, optional ML reranking, Ollama offline mode, streaming answers, and local multi-user workspaces.

## Setup

```bash
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

Create `.env` from `.env.example`, then run:

```bash
streamlit run app.py
```

For hosting, authentication, secrets, persistence, and launch verification, see [DEPLOYMENT.md](DEPLOYMENT.md). For the API and integration contract, see [API.md](API.md). For the full production implementation plan, see [ROADMAP.md](ROADMAP.md).

Upload safety limits are configurable through `.env`: uploads default to 50 MB, collection ZIPs to 100 files and 250 MB uncompressed, PDFs to 200 pages, and document processing to 180 seconds. Streamlit's upload cap is set to 50 MB in `.streamlit/config.toml`.

Gemini is the default provider. For offline mode, install Ollama, pull a chat model such as `llama3.2` and an embedding model such as `nomic-embed-text`, then choose `Ollama Offline` inside the app. ML reranking uses `cross-encoder/ms-marco-MiniLM-L-6-v2` and is enabled from the AI settings panel.

Implemented feature areas:

- Compare two documents with an AI change summary and unified diff.
- Jump from each source result to its highlighted preview.
- Filter by file type, filename, page, category, tag, and minimum relevance.
- Manage individual indexed files: preview, rename, delete, reindex, tag, and categorize.
- Export collection chat history as TXT, Markdown, or DOCX.
- Optional cross-encoder reranking.
- Gemini Cloud or Ollama Offline provider selection.
- Streaming answers with `st.write_stream`.
- Optional layout-aware OCR that preserves detected block, paragraph, and line order.
- RAG quality checks with citation validation, prompt-injection guards, and Helpful / Not helpful feedback.
- Versioned offline RAG evaluation cases and scoring via `python -m scripts.rag_evaluation`.
- Optional Sentry monitoring, structured JSON logs, latency metrics, and Gemini usage/cost telemetry.
- Auth0-subject-backed workspace identities and PostgreSQL memberships with owner/admin/editor/viewer roles.
- Versioned PostgreSQL migrations with fixed-dimension pgvector storage and an HNSW cosine index.
- Production readiness checks, workspace quotas, durable collection deletion, retention, and R2 orphan cleanup.
- Local account registration, login, logout, isolated workspaces, and persisted chat history.
- Secure versioned FastAPI REST endpoints for workspace identity, collections, hybrid search, summaries, and document chat, with OpenAPI/Swagger docs.
- Multipart document upload through the API with R2 staging, duplicate checks, quota enforcement, asynchronous OCR/indexing, job progress, retry, and cancel controls.

Authentication supports local SQLite accounts with PBKDF2 password hashes and Streamlit OIDC. The OIDC flow uses the unnamed `[auth]` provider from `.streamlit/secrets.toml`; deployment configuration is documented in [DEPLOYMENT.md](DEPLOYMENT.md).

Collection imports accept JSON documents and metadata only. Any supplied FAISS index is ignored and rebuilt locally; the app loads only native FAISS index binaries and reconstructs the document store from `documents.json`.

CI runs compilation and pytest through `.github/workflows/ci.yml`. A Docker-based Render deployment template is provided in `render.yaml` with a persistent `/app/data` disk. See [DEPLOYMENT.md](DEPLOYMENT.md) for deployment and storage guidance.

When PostgreSQL storage is enabled, set `VECTOR_DIMENSIONS` consistently for the embedding model and run `python -m scripts.migrate` before the first application start. Existing vectors with a different dimension are rejected during migration so they can be re-embedded intentionally.

Use `python -m scripts.healthcheck` to verify PostgreSQL/pgvector, R2, Redis, and required Gemini configuration. Run `python -m scripts.lifecycle_cleanup --dry-run` before scheduling `python -m scripts.lifecycle_cleanup` as a daily production maintenance task.

For a deployed HTTP smoke test, run `python -m scripts.deployment_smoke_test --url https://your-app.example.com`. For strict staging validation of PostgreSQL, pgvector, R2, Redis, Gemini, and OIDC, configure the production environment and run `python -m scripts.staging_validation`.

Production hardening probes are available with `python -m scripts.r2_backup_restore_test`, `python -m scripts.queue_validation`, `python -m scripts.load_test --url https://your-app.example.com/_stcore/health`, and `python -m scripts.rollback_verification --current-url https://current.example.com --rollback-url https://previous.example.com`. Review [PUBLIC_LAUNCH_CHECKLIST.md](PUBLIC_LAUNCH_CHECKLIST.md) before launch.

Local mode also supports document version history, duplicate upload detection, saved searches, source bookmarks, persistent comparison history, and ZIP backup verification.

External integration tests are opt-in: set `RUN_EXTERNAL_TESTS=1` with `GOOGLE_API_KEY` for Gemini, or set `RUN_OLLAMA_TESTS=1` with a running local Ollama service. Plain `pytest` skips these network-dependent tests.

PDF extraction uses the maintained `pypdf` package.

Generated local folders are ignored by Git: `collections/`, `backups/`, `faiss_index/`, `workspaces/`, `coverage/`, and `portfolio_screenshot_work/`.

## Project structure

- `app.py` - Streamlit application entrypoint.
- `api.py` - API-key protected FastAPI v1 integration service.
- `chat_with_docs/` - reusable application modules for storage, retrieval, queueing, observability, security, and workspace features.
- `scripts/` - deployment, migration, worker, validation, and maintenance commands; run them with `python -m scripts.<name>`.
- `tests/` - automated tests.
- `migrations/`, `evaluation/`, and `monitoring/` - database, RAG evaluation, and monitoring assets.
