CREATE TABLE IF NOT EXISTS app_notifications (
    notification_id TEXT PRIMARY KEY,
    workspace_id TEXT NOT NULL,
    recipient TEXT NOT NULL,
    kind TEXT NOT NULL,
    title TEXT NOT NULL,
    body TEXT NOT NULL DEFAULT '',
    dedupe_key TEXT NOT NULL DEFAULT '',
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    read_at TIMESTAMPTZ
);

CREATE INDEX IF NOT EXISTS app_notifications_scope_idx
    ON app_notifications(workspace_id, recipient, created_at DESC);

CREATE TABLE IF NOT EXISTS app_notification_preferences (
    workspace_id TEXT NOT NULL,
    recipient TEXT NOT NULL,
    preferences JSONB NOT NULL DEFAULT '{}'::jsonb,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY(workspace_id, recipient)
);

CREATE TABLE IF NOT EXISTS app_share_links (
    share_id TEXT PRIMARY KEY,
    workspace_id TEXT NOT NULL,
    collection_name TEXT NOT NULL,
    file_name TEXT NOT NULL,
    documents_path TEXT NOT NULL,
    token_hash TEXT NOT NULL UNIQUE,
    permission TEXT NOT NULL DEFAULT 'view',
    created_at TIMESTAMPTZ NOT NULL,
    expires_at TIMESTAMPTZ NOT NULL,
    revoked BOOLEAN NOT NULL DEFAULT FALSE,
    access_count INTEGER NOT NULL DEFAULT 0,
    last_accessed_at TIMESTAMPTZ
);

CREATE INDEX IF NOT EXISTS app_share_links_scope_idx
    ON app_share_links(workspace_id, collection_name, file_name, expires_at);

CREATE TABLE IF NOT EXISTS app_share_link_accesses (
    id BIGSERIAL PRIMARY KEY,
    share_id TEXT NOT NULL REFERENCES app_share_links(share_id) ON DELETE CASCADE,
    action TEXT NOT NULL DEFAULT 'view',
    accessed_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
