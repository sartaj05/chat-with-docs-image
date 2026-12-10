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

## Deployment

### Streamlit Community Cloud

The current test deployment uses Streamlit Community Cloud. Use the following process for a new deployment or a redeploy after changing authentication:

1. Push the repository to GitHub and create the app from `app.py`.
2. Confirm that `requirements.txt` contains `streamlit[auth]>=1.66.0`.
3. Create a Google OAuth web client. Add these authorized redirect URIs:
   - Local: `http://localhost:8501/oauth2callback`
   - Deployed: `https://YOUR_APP_SUBDOMAIN.streamlit.app/oauth2callback`
4. In the Streamlit app settings, open **Secrets** and paste the following TOML, replacing every placeholder:

```toml
GOOGLE_API_KEY = "your-google-gemini-api-key"

[auth]
redirect_uri = "https://YOUR_APP_SUBDOMAIN.streamlit.app/oauth2callback"
cookie_secret = "a-long-random-secret"
client_id = "your-google-oauth-client-id"
client_secret = "your-google-oauth-client-secret"
server_metadata_url = "https://accounts.google.com/.well-known/openid-configuration"
```

5. Save the secrets and reboot/redeploy the app.
6. Open the deployed URL and verify that the OIDC button no longer shows an Authlib or configuration error.

Never commit `.streamlit/secrets.toml`, API keys, OAuth client secrets, or cookie secrets. The checked-in `.streamlit/secrets.toml.example` is a placeholder-only template.

### Deployment storage warning

The app writes SQLite, JSON, FAISS indexes, backups, and user workspaces under `APP_DATA_DIR`. Streamlit Community Cloud is suitable for testing, but runtime-generated files are not guaranteed to persist across sessions or restarts. Use the app's collection export before rebooting during testing.

For public production use, move user data to durable external database/object storage, or deploy the Docker configuration on a host with persistent storage. The included `render.yaml` and `Dockerfile` use `/app/data` as the persistent data directory; configure `GOOGLE_API_KEY` and the Streamlit authentication secrets through the hosting provider's secret management instead of committing them.

### Deployment smoke test

After every deployment, test the complete path with a small sample document:

1. Open the app and sign in with OIDC.
2. Upload and process a PDF or image.
3. Generate a summary and ask a document question.
4. Download an export and verify source citations.
5. Log out and confirm that the sign-in page returns.
6. Reboot the app and verify the expected data-persistence behavior for the selected host.

Local checks before pushing are:

```bash
python -m py_compile app.py dashboard_memory_suggestions.py source_preview.py
python -m pytest -q
```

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
- Local account registration, login, logout, isolated workspaces, and persisted chat history.

Authentication supports local SQLite accounts with PBKDF2 password hashes and Streamlit OIDC. The OIDC flow uses the unnamed `[auth]` provider from `.streamlit/secrets.toml`; see the deployment instructions above for callback URLs and hosted secrets.

Collection imports accept JSON documents and metadata only. Any supplied FAISS index is ignored and rebuilt locally; the app loads only native FAISS index binaries and reconstructs the document store from `documents.json`.

CI runs compilation and pytest through `.github/workflows/ci.yml`. A Docker-based Render deployment template is provided in `render.yaml` with a persistent `/app/data` disk. The app stores JSON, SQLite, FAISS, backups, and workspaces under `APP_DATA_DIR`; Docker deployments can mount `/app/data` as a volume.

External integration tests are opt-in: set `RUN_EXTERNAL_TESTS=1` with `GOOGLE_API_KEY` for Gemini, or set `RUN_OLLAMA_TESTS=1` with a running local Ollama service. Plain `pytest` skips these network-dependent tests.

PDF extraction uses the maintained `pypdf` package.

Generated local folders are ignored by Git: `collections/`, `backups/`, `faiss_index/`, `workspaces/`, and `users.json`.
