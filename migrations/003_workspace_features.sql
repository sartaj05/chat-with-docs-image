-- Durable records for version history, saved searches, bookmarks, and comparisons.

CREATE TABLE IF NOT EXISTS app_document_versions (
    version_id TEXT PRIMARY KEY,
    workspace_id TEXT NOT NULL,
    collection_name TEXT NOT NULL,
    version_number INTEGER NOT NULL,
    reason TEXT NOT NULL,
    document_count INTEGER NOT NULL DEFAULT 0,
    files JSONB NOT NULL DEFAULT '[]'::jsonb,
    documents JSONB NOT NULL DEFAULT '[]'::jsonb,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS app_document_versions_scope_idx
    ON app_document_versions(workspace_id, collection_name, created_at DESC);

CREATE TABLE IF NOT EXISTS app_saved_searches (
    search_id TEXT PRIMARY KEY,
    workspace_id TEXT NOT NULL,
    username TEXT,
    name TEXT NOT NULL,
    query TEXT NOT NULL DEFAULT '',
    filters JSONB NOT NULL DEFAULT '{}'::jsonb,
    collection_name TEXT NOT NULL,
    search_mode TEXT NOT NULL,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    UNIQUE(workspace_id, collection_name, name)
);

CREATE TABLE IF NOT EXISTS app_bookmarks (
    bookmark_id TEXT PRIMARY KEY,
    workspace_id TEXT NOT NULL,
    collection_name TEXT NOT NULL,
    file_name TEXT NOT NULL,
    file_type TEXT,
    page TEXT,
    chunk TEXT,
    label TEXT,
    preview TEXT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS app_bookmarks_scope_idx
    ON app_bookmarks(workspace_id, collection_name, created_at DESC);

CREATE TABLE IF NOT EXISTS app_comparisons (
    comparison_id TEXT PRIMARY KEY,
    workspace_id TEXT NOT NULL,
    collection_name TEXT NOT NULL,
    old_name TEXT NOT NULL,
    new_name TEXT NOT NULL,
    old_sha256 TEXT,
    new_sha256 TEXT,
    diff_text TEXT NOT NULL DEFAULT '',
    summary TEXT NOT NULL DEFAULT '',
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS app_comparisons_scope_idx
    ON app_comparisons(workspace_id, collection_name, created_at DESC);
