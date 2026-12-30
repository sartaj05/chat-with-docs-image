CREATE TABLE IF NOT EXISTS app_chat_threads (
    thread_id TEXT PRIMARY KEY,
    workspace_id TEXT NOT NULL,
    collection_name TEXT NOT NULL,
    title TEXT NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    UNIQUE(workspace_id, collection_name, title)
);

CREATE INDEX IF NOT EXISTS app_chat_threads_scope_idx
    ON app_chat_threads(workspace_id, collection_name, created_at);

ALTER TABLE app_chat_messages
    ADD COLUMN IF NOT EXISTS thread_id TEXT NOT NULL DEFAULT 'default';

CREATE INDEX IF NOT EXISTS app_chat_messages_thread_idx
    ON app_chat_messages(workspace_id, collection_name, thread_id, created_at);
