-- Baseline schema for the durable storage adapter.
-- VECTOR_DIMENSIONS is substituted by the migration runner from the
-- VECTOR_DIMENSIONS environment variable before this file is executed.

CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS app_documents (
    id BIGSERIAL PRIMARY KEY,
    workspace_id TEXT NOT NULL,
    collection_name TEXT NOT NULL,
    file_name TEXT NOT NULL,
    chunk_number INTEGER NOT NULL,
    page_content TEXT NOT NULL,
    metadata JSONB NOT NULL DEFAULT '{}'::jsonb,
    embedding vector({{VECTOR_DIMENSIONS}}),
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    UNIQUE(workspace_id, collection_name, file_name, chunk_number)
);

CREATE TABLE IF NOT EXISTS app_file_metadata (
    workspace_id TEXT NOT NULL,
    collection_name TEXT NOT NULL,
    file_name TEXT NOT NULL,
    metadata JSONB NOT NULL DEFAULT '{}'::jsonb,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY(workspace_id, collection_name, file_name)
);

CREATE TABLE IF NOT EXISTS app_chat_messages (
    id BIGSERIAL PRIMARY KEY,
    workspace_id TEXT NOT NULL,
    collection_name TEXT NOT NULL,
    question TEXT NOT NULL,
    answer TEXT NOT NULL,
    sources JSONB NOT NULL DEFAULT '[]'::jsonb,
    search_mode TEXT,
    source_query TEXT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS app_audit_events (
    id BIGSERIAL PRIMARY KEY,
    workspace_id TEXT,
    username TEXT,
    action TEXT NOT NULL,
    target TEXT,
    details JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS app_objects (
    object_key TEXT PRIMARY KEY,
    workspace_id TEXT NOT NULL,
    collection_name TEXT,
    object_kind TEXT NOT NULL,
    checksum TEXT,
    size_bytes BIGINT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS app_processing_jobs (
    job_id TEXT PRIMARY KEY,
    workspace_id TEXT NOT NULL,
    collection_name TEXT NOT NULL,
    status TEXT NOT NULL,
    progress INTEGER NOT NULL DEFAULT 0,
    message TEXT NOT NULL DEFAULT '',
    error TEXT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS app_answer_feedback (
    feedback_id TEXT PRIMARY KEY,
    response_id TEXT NOT NULL,
    workspace_id TEXT NOT NULL,
    username TEXT,
    collection_name TEXT NOT NULL,
    question TEXT NOT NULL,
    answer TEXT NOT NULL,
    rating TEXT NOT NULL,
    citation_validation JSONB NOT NULL DEFAULT '{}'::jsonb,
    model TEXT,
    search_mode TEXT,
    retrieval_settings JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS app_model_usage (
    id BIGSERIAL PRIMARY KEY,
    workspace_id TEXT,
    username TEXT,
    provider TEXT NOT NULL,
    model TEXT NOT NULL,
    operation TEXT NOT NULL,
    input_tokens INTEGER NOT NULL DEFAULT 0,
    output_tokens INTEGER NOT NULL DEFAULT 0,
    total_tokens INTEGER NOT NULL DEFAULT 0,
    estimated_cost_usd NUMERIC(18, 8) NOT NULL DEFAULT 0,
    latency_ms NUMERIC(12, 2) NOT NULL DEFAULT 0,
    status TEXT NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS app_identities (
    user_id TEXT PRIMARY KEY,
    auth_subject TEXT UNIQUE NOT NULL,
    email TEXT,
    display_name TEXT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS app_workspaces (
    workspace_id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    owner_user_id TEXT NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS app_workspace_memberships (
    workspace_id TEXT NOT NULL,
    user_id TEXT NOT NULL,
    role TEXT NOT NULL CHECK (role IN ('owner', 'admin', 'editor', 'viewer')),
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY(workspace_id, user_id)
);

CREATE INDEX IF NOT EXISTS app_documents_scope_idx
    ON app_documents(workspace_id, collection_name);
CREATE INDEX IF NOT EXISTS app_processing_jobs_scope_idx
    ON app_processing_jobs(workspace_id, updated_at DESC);
CREATE INDEX IF NOT EXISTS app_answer_feedback_scope_idx
    ON app_answer_feedback(workspace_id, created_at DESC);
CREATE INDEX IF NOT EXISTS app_model_usage_scope_idx
    ON app_model_usage(workspace_id, created_at DESC);
CREATE INDEX IF NOT EXISTS app_workspace_memberships_user_idx
    ON app_workspace_memberships(user_id, workspace_id);
