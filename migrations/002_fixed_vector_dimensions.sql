-- Make the vector contract explicit and add the cosine-similarity index.
-- Existing rows are checked before the type change so a mixed embedding
-- model cannot silently produce invalid or misleading search results.

DO $$
BEGIN
    IF EXISTS (
        SELECT 1
        FROM app_documents
        WHERE embedding IS NOT NULL
          AND vector_dims(embedding) <> {{VECTOR_DIMENSIONS}}
    ) THEN
        RAISE EXCEPTION
            'Existing app_documents embeddings do not match VECTOR_DIMENSIONS={{VECTOR_DIMENSIONS}}. Re-embed the collection before applying this migration.';
    END IF;
END $$;

ALTER TABLE app_documents
    ALTER COLUMN embedding TYPE vector({{VECTOR_DIMENSIONS}})
    USING embedding;

CREATE INDEX IF NOT EXISTS app_documents_embedding_hnsw_idx
    ON app_documents USING hnsw (embedding vector_cosine_ops);
