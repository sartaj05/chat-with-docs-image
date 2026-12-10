"""Optional PostgreSQL and S3-compatible storage for production deployments.

The local filesystem remains the default for development. Set
``DURABLE_STORAGE_MODE=dual-write`` while migrating, or ``postgres`` to read and
write document metadata, vectors, file metadata, and chat history from
PostgreSQL. Cloudflare R2 is used through its S3-compatible API when its
credentials are configured.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from datetime import datetime, timezone
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple


class DurableStorageError(RuntimeError):
    """Raised when a configured production storage operation fails."""


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def vector_literal(values: Optional[Sequence[float]]) -> Optional[str]:
    if values is None:
        return None
    return "[" + ",".join(str(float(value)) for value in values) + "]"


def safe_object_part(value: str) -> str:
    return re.sub(r"[^a-zA-Z0-9._-]+", "_", str(value).strip()) or "unknown"


class DurableStorage:
    def __init__(self) -> None:
        self.mode = os.getenv("DURABLE_STORAGE_MODE", "local").strip().lower()
        self.database_url = os.getenv("DATABASE_URL", "").strip()
        self.r2_endpoint_url = os.getenv("R2_ENDPOINT_URL", "").strip()
        self.r2_bucket_name = os.getenv("R2_BUCKET_NAME", "").strip()
        self.r2_access_key_id = os.getenv("R2_ACCESS_KEY_ID", "").strip()
        self.r2_secret_access_key = os.getenv("R2_SECRET_ACCESS_KEY", "").strip()
        self.r2_region = os.getenv("R2_REGION", "auto").strip() or "auto"
        self._schema_initialized = False
        self._r2_client = None

    @property
    def postgres_enabled(self) -> bool:
        return self.mode in {"dual-write", "postgres"} and bool(self.database_url)

    @property
    def postgres_read_enabled(self) -> bool:
        return self.mode == "postgres" and bool(self.database_url)

    @property
    def r2_enabled(self) -> bool:
        return all((
            self.r2_endpoint_url,
            self.r2_bucket_name,
            self.r2_access_key_id,
            self.r2_secret_access_key,
        ))

    def status(self) -> Dict[str, Any]:
        return {
            "mode": self.mode,
            "postgres_configured": self.postgres_enabled,
            "r2_configured": self.r2_enabled,
        }

    def _connect(self):
        if not self.database_url:
            raise DurableStorageError("DATABASE_URL is not configured.")
        try:
            import psycopg
            from psycopg.rows import dict_row
        except ImportError as error:
            raise DurableStorageError("Install psycopg[binary] to use PostgreSQL storage.") from error
        return psycopg.connect(self.database_url, row_factory=dict_row)

    def initialize_schema(self) -> None:
        if not self.postgres_enabled or self._schema_initialized:
            return
        try:
            with self._connect() as connection:
                with connection.cursor() as cursor:
                    cursor.execute("CREATE EXTENSION IF NOT EXISTS vector")
                    cursor.execute(
                        """
                        CREATE TABLE IF NOT EXISTS app_documents (
                            id BIGSERIAL PRIMARY KEY,
                            workspace_id TEXT NOT NULL,
                            collection_name TEXT NOT NULL,
                            file_name TEXT NOT NULL,
                            chunk_number INTEGER NOT NULL,
                            page_content TEXT NOT NULL,
                            metadata JSONB NOT NULL DEFAULT '{}'::jsonb,
                            embedding vector,
                            created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                            UNIQUE(workspace_id, collection_name, file_name, chunk_number)
                        )
                        """
                    )
                    cursor.execute(
                        """
                        CREATE TABLE IF NOT EXISTS app_file_metadata (
                            workspace_id TEXT NOT NULL,
                            collection_name TEXT NOT NULL,
                            file_name TEXT NOT NULL,
                            metadata JSONB NOT NULL DEFAULT '{}'::jsonb,
                            updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                            PRIMARY KEY(workspace_id, collection_name, file_name)
                        )
                        """
                    )
                    cursor.execute(
                        """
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
                        )
                        """
                    )
                    cursor.execute(
                        """
                        CREATE TABLE IF NOT EXISTS app_audit_events (
                            id BIGSERIAL PRIMARY KEY,
                            workspace_id TEXT,
                            username TEXT,
                            action TEXT NOT NULL,
                            target TEXT,
                            details JSONB NOT NULL DEFAULT '{}'::jsonb,
                            created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
                        )
                        """
                    )
                    cursor.execute(
                        """
                        CREATE TABLE IF NOT EXISTS app_objects (
                            object_key TEXT PRIMARY KEY,
                            workspace_id TEXT NOT NULL,
                            collection_name TEXT,
                            object_kind TEXT NOT NULL,
                            checksum TEXT,
                            size_bytes BIGINT,
                            created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
                        )
                        """
                    )
                    cursor.execute(
                        """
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
                        )
                        """
                    )
                    cursor.execute(
                        """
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
                        )
                        """
                    )
                    cursor.execute(
                        """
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
                        )
                        """
                    )
                    cursor.execute(
                        """
                        CREATE TABLE IF NOT EXISTS app_identities (
                            user_id TEXT PRIMARY KEY,
                            auth_subject TEXT UNIQUE NOT NULL,
                            email TEXT,
                            display_name TEXT,
                            created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                            updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
                        )
                        """
                    )
                    cursor.execute(
                        """
                        CREATE TABLE IF NOT EXISTS app_workspaces (
                            workspace_id TEXT PRIMARY KEY,
                            name TEXT NOT NULL,
                            owner_user_id TEXT NOT NULL,
                            created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                            updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
                        )
                        """
                    )
                    cursor.execute(
                        """
                        CREATE TABLE IF NOT EXISTS app_workspace_memberships (
                            workspace_id TEXT NOT NULL,
                            user_id TEXT NOT NULL,
                            role TEXT NOT NULL CHECK (role IN ('owner', 'admin', 'editor', 'viewer')),
                            created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                            updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                            PRIMARY KEY(workspace_id, user_id)
                        )
                        """
                    )
                    cursor.execute(
                        "CREATE INDEX IF NOT EXISTS app_documents_scope_idx "
                        "ON app_documents(workspace_id, collection_name)"
                    )
                    cursor.execute(
                        "CREATE INDEX IF NOT EXISTS app_processing_jobs_scope_idx "
                        "ON app_processing_jobs(workspace_id, updated_at DESC)"
                    )
                    cursor.execute(
                        "CREATE INDEX IF NOT EXISTS app_answer_feedback_scope_idx "
                        "ON app_answer_feedback(workspace_id, created_at DESC)"
                    )
                    cursor.execute(
                        "CREATE INDEX IF NOT EXISTS app_model_usage_scope_idx "
                        "ON app_model_usage(workspace_id, created_at DESC)"
                    )
                    cursor.execute(
                        "CREATE INDEX IF NOT EXISTS app_workspace_memberships_user_idx "
                        "ON app_workspace_memberships(user_id, workspace_id)"
                    )
            self._schema_initialized = True
        except Exception as error:
            raise DurableStorageError(f"PostgreSQL schema initialization failed: {error}") from error

    def _workspace_scope(self, workspace_id: str, collection_name: str) -> Tuple[str, str]:
        if not workspace_id or not collection_name:
            raise DurableStorageError("workspace_id and collection_name are required.")
        return workspace_id, collection_name

    def save_documents(
        self,
        workspace_id: str,
        collection_name: str,
        documents: Iterable[Dict[str, Any]],
        embeddings: Optional[Iterable[Optional[Sequence[float]]]] = None,
    ) -> None:
        if not self.postgres_enabled:
            return
        self.initialize_schema()
        workspace_id, collection_name = self._workspace_scope(workspace_id, collection_name)
        embedding_values = list(embeddings) if embeddings is not None else []
        rows = list(documents)
        try:
            with self._connect() as connection:
                with connection.cursor() as cursor:
                    cursor.execute(
                        "DELETE FROM app_documents WHERE workspace_id = %s AND collection_name = %s",
                        (workspace_id, collection_name)
                    )
                    for index, document in enumerate(rows):
                        metadata = document.get("metadata", {}) or {}
                        file_name = str(metadata.get("file_name", "Unknown"))
                        chunk_number = int(metadata.get("chunk", index + 1) or index + 1)
                        embedding = vector_literal(embedding_values[index]) if index < len(embedding_values) else None
                        cursor.execute(
                            """
                            INSERT INTO app_documents(
                                workspace_id, collection_name, file_name, chunk_number,
                                page_content, metadata, embedding
                            ) VALUES (%s, %s, %s, %s, %s, %s::jsonb, %s::vector)
                            """,
                            (
                                workspace_id,
                                collection_name,
                                file_name,
                                chunk_number,
                                document.get("page_content", ""),
                                json.dumps(metadata, ensure_ascii=False),
                                embedding,
                            )
                        )
        except Exception as error:
            raise DurableStorageError(f"Could not save documents to PostgreSQL: {error}") from error

    def load_documents(self, workspace_id: str, collection_name: str) -> List[Dict[str, Any]]:
        if not self.postgres_read_enabled:
            return []
        self.initialize_schema()
        workspace_id, collection_name = self._workspace_scope(workspace_id, collection_name)
        try:
            with self._connect() as connection:
                with connection.cursor() as cursor:
                    cursor.execute(
                        """
                        SELECT page_content, metadata
                        FROM app_documents
                        WHERE workspace_id = %s AND collection_name = %s
                        ORDER BY id
                        """,
                        (workspace_id, collection_name)
                    )
                    return [dict(row) for row in cursor.fetchall()]
        except Exception as error:
            raise DurableStorageError(f"Could not load documents from PostgreSQL: {error}") from error

    def list_collections(self, workspace_id: str) -> List[str]:
        if not self.postgres_read_enabled:
            return []
        self.initialize_schema()
        try:
            with self._connect() as connection:
                with connection.cursor() as cursor:
                    cursor.execute(
                        """
                        SELECT DISTINCT collection_name
                        FROM app_documents
                        WHERE workspace_id = %s
                        ORDER BY collection_name
                        """,
                        (workspace_id,)
                    )
                    return [row["collection_name"] for row in cursor.fetchall()]
        except Exception as error:
            raise DurableStorageError(f"Could not list collections from PostgreSQL: {error}") from error

    def vector_search(
        self,
        workspace_id: str,
        collection_name: str,
        query_embedding: Sequence[float],
        limit: int = 8,
    ) -> List[Tuple[Dict[str, Any], float]]:
        if not self.postgres_read_enabled:
            return []
        self.initialize_schema()
        workspace_id, collection_name = self._workspace_scope(workspace_id, collection_name)
        query_vector = vector_literal(query_embedding)
        try:
            with self._connect() as connection:
                with connection.cursor() as cursor:
                    cursor.execute(
                        """
                        SELECT page_content, metadata,
                               1 - (embedding <=> %s::vector) AS score
                        FROM app_documents
                        WHERE workspace_id = %s
                          AND collection_name = %s
                          AND embedding IS NOT NULL
                        ORDER BY embedding <=> %s::vector
                        LIMIT %s
                        """,
                        (query_vector, workspace_id, collection_name, query_vector, max(1, limit))
                    )
                    return [
                        ({"page_content": row["page_content"], "metadata": row["metadata"]}, float(row["score"] or 0.0))
                        for row in cursor.fetchall()
                    ]
        except Exception as error:
            raise DurableStorageError(f"PostgreSQL vector search failed: {error}") from error

    def save_file_metadata(self, workspace_id: str, collection_name: str, metadata: Dict[str, Any]) -> None:
        if not self.postgres_enabled:
            return
        self.initialize_schema()
        try:
            with self._connect() as connection:
                with connection.cursor() as cursor:
                    cursor.execute(
                        "DELETE FROM app_file_metadata WHERE workspace_id = %s AND collection_name = %s",
                        (workspace_id, collection_name)
                    )
                    for file_name, item in metadata.items():
                        cursor.execute(
                            """
                            INSERT INTO app_file_metadata(workspace_id, collection_name, file_name, metadata)
                            VALUES (%s, %s, %s, %s::jsonb)
                            """,
                            (workspace_id, collection_name, file_name, json.dumps(item or {}, ensure_ascii=False))
                        )
        except Exception as error:
            raise DurableStorageError(f"Could not save file metadata to PostgreSQL: {error}") from error

    def load_file_metadata(self, workspace_id: str, collection_name: str) -> Dict[str, Any]:
        if not self.postgres_read_enabled:
            return {}
        self.initialize_schema()
        try:
            with self._connect() as connection:
                with connection.cursor() as cursor:
                    cursor.execute(
                        "SELECT file_name, metadata FROM app_file_metadata WHERE workspace_id = %s AND collection_name = %s",
                        (workspace_id, collection_name)
                    )
                    return {row["file_name"]: row["metadata"] or {} for row in cursor.fetchall()}
        except Exception as error:
            raise DurableStorageError(f"Could not load file metadata from PostgreSQL: {error}") from error

    def save_chat_history(self, workspace_id: str, collection_name: str, history: List[Dict[str, Any]]) -> None:
        if not self.postgres_enabled:
            return
        self.initialize_schema()
        try:
            with self._connect() as connection:
                with connection.cursor() as cursor:
                    cursor.execute(
                        "DELETE FROM app_chat_messages WHERE workspace_id = %s AND collection_name = %s",
                        (workspace_id, collection_name)
                    )
                    for item in history:
                        cursor.execute(
                            """
                            INSERT INTO app_chat_messages(
                                workspace_id, collection_name, question, answer,
                                sources, search_mode, source_query
                            ) VALUES (%s, %s, %s, %s, %s::jsonb, %s, %s)
                            """,
                            (
                                workspace_id,
                                collection_name,
                                item.get("question", ""),
                                item.get("answer", ""),
                                json.dumps(item.get("sources", []), ensure_ascii=False),
                                item.get("search_mode", ""),
                                item.get("source_query", ""),
                            )
                        )
        except Exception as error:
            raise DurableStorageError(f"Could not save chat history to PostgreSQL: {error}") from error

    def load_chat_history(self, workspace_id: str, collection_name: str) -> List[Dict[str, Any]]:
        if not self.postgres_read_enabled:
            return []
        self.initialize_schema()
        try:
            with self._connect() as connection:
                with connection.cursor() as cursor:
                    cursor.execute(
                        """
                        SELECT question, answer, sources, search_mode, source_query
                        FROM app_chat_messages
                        WHERE workspace_id = %s AND collection_name = %s
                        ORDER BY id
                        """,
                        (workspace_id, collection_name)
                    )
                    return [
                        {
                            "question": row["question"],
                            "answer": row["answer"],
                            "sources": row["sources"] or [],
                            "search_mode": row["search_mode"] or "",
                            "source_query": row["source_query"] or "",
                        }
                        for row in cursor.fetchall()
                    ]
        except Exception as error:
            raise DurableStorageError(f"Could not load chat history from PostgreSQL: {error}") from error

    def save_audit_event(
        self,
        workspace_id: Optional[str],
        username: Optional[str],
        action: str,
        target: str,
        details: Dict[str, Any],
    ) -> None:
        if not self.postgres_enabled:
            return
        self.initialize_schema()
        with self._connect() as connection:
            with connection.cursor() as cursor:
                cursor.execute(
                    """
                    INSERT INTO app_audit_events(workspace_id, username, action, target, details)
                    VALUES (%s, %s, %s, %s, %s::jsonb)
                    """,
                    (workspace_id, username, action, target, json.dumps(details or {}, ensure_ascii=False))
                )

    def save_processing_job(
        self,
        job_id: str,
        workspace_id: str,
        collection_name: str,
        status: str,
        progress: int = 0,
        message: str = "",
        error: str = "",
    ) -> None:
        if not self.postgres_enabled:
            return
        self.initialize_schema()
        try:
            with self._connect() as connection:
                with connection.cursor() as cursor:
                    cursor.execute(
                        """
                        INSERT INTO app_processing_jobs(
                            job_id, workspace_id, collection_name, status,
                            progress, message, error
                        ) VALUES (%s, %s, %s, %s, %s, %s, %s)
                        ON CONFLICT (job_id) DO UPDATE SET
                            status = EXCLUDED.status,
                            progress = EXCLUDED.progress,
                            message = EXCLUDED.message,
                            error = EXCLUDED.error,
                            updated_at = NOW()
                        WHERE app_processing_jobs.status NOT IN ('completed', 'failed')
                           OR EXCLUDED.status <> 'queued'
                        """,
                        (
                            job_id,
                            workspace_id,
                            collection_name,
                            status,
                            max(0, min(100, int(progress))),
                            message or "",
                            error or None,
                        )
                    )
        except Exception as db_error:
            raise DurableStorageError(f"Could not save processing job to PostgreSQL: {db_error}") from db_error

    def load_processing_job(self, job_id: str) -> Optional[Dict[str, Any]]:
        if not self.postgres_read_enabled:
            return None
        self.initialize_schema()
        try:
            with self._connect() as connection:
                with connection.cursor() as cursor:
                    cursor.execute(
                        """
                        SELECT job_id, workspace_id, collection_name, status,
                               progress, message, error, created_at, updated_at
                        FROM app_processing_jobs
                        WHERE job_id = %s
                        """,
                        (job_id,)
                    )
                    row = cursor.fetchone()
                    return dict(row) if row else None
        except Exception as db_error:
            raise DurableStorageError(f"Could not load processing job from PostgreSQL: {db_error}") from db_error

    def list_processing_jobs(self, workspace_id: str, limit: int = 10) -> List[Dict[str, Any]]:
        if not self.postgres_read_enabled:
            return []
        self.initialize_schema()
        try:
            with self._connect() as connection:
                with connection.cursor() as cursor:
                    cursor.execute(
                        """
                        SELECT job_id, workspace_id, collection_name, status,
                               progress, message, error, created_at, updated_at
                        FROM app_processing_jobs
                        WHERE workspace_id = %s
                        ORDER BY updated_at DESC
                        LIMIT %s
                        """,
                        (workspace_id, max(1, min(50, int(limit))))
                    )
                    return [dict(row) for row in cursor.fetchall()]
        except Exception as db_error:
            raise DurableStorageError(f"Could not list processing jobs from PostgreSQL: {db_error}") from db_error

    def save_answer_feedback(self, feedback: Dict[str, Any]) -> None:
        if not self.postgres_enabled:
            return
        self.initialize_schema()
        try:
            with self._connect() as connection:
                with connection.cursor() as cursor:
                    cursor.execute(
                        """
                        INSERT INTO app_answer_feedback(
                            feedback_id, response_id, workspace_id, username,
                            collection_name, question, answer, rating,
                            citation_validation, model, search_mode, retrieval_settings
                        ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s::jsonb, %s, %s, %s::jsonb)
                        ON CONFLICT (feedback_id) DO UPDATE SET
                            rating = EXCLUDED.rating,
                            citation_validation = EXCLUDED.citation_validation,
                            model = EXCLUDED.model,
                            search_mode = EXCLUDED.search_mode,
                            retrieval_settings = EXCLUDED.retrieval_settings
                        """,
                        (
                            feedback["feedback_id"],
                            feedback["response_id"],
                            feedback["workspace_id"],
                            feedback.get("username"),
                            feedback["collection_name"],
                            feedback["question"],
                            feedback["answer"],
                            feedback["rating"],
                            json.dumps(feedback.get("citation_validation", {}), ensure_ascii=False),
                            feedback.get("model", ""),
                            feedback.get("search_mode", ""),
                            json.dumps(feedback.get("retrieval_settings", {}), ensure_ascii=False),
                        )
                    )
        except Exception as db_error:
            raise DurableStorageError(f"Could not save answer feedback to PostgreSQL: {db_error}") from db_error

    def save_model_usage(
        self,
        usage: Dict[str, Any],
        workspace_id: Optional[str] = None,
        username: Optional[str] = None,
    ) -> None:
        if not self.postgres_enabled:
            return
        self.initialize_schema()
        try:
            with self._connect() as connection:
                with connection.cursor() as cursor:
                    cursor.execute(
                        """
                        INSERT INTO app_model_usage(
                            workspace_id, username, provider, model, operation,
                            input_tokens, output_tokens, total_tokens,
                            estimated_cost_usd, latency_ms, status
                        ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                        """,
                        (
                            workspace_id,
                            username,
                            usage.get("provider", ""),
                            usage.get("model", ""),
                            usage.get("operation", ""),
                            int(usage.get("input_tokens", 0)),
                            int(usage.get("output_tokens", 0)),
                            int(usage.get("total_tokens", 0)),
                            float(usage.get("estimated_cost_usd", 0.0)),
                            float(usage.get("latency_ms", 0.0)),
                            usage.get("status", "ok"),
                        )
                    )
        except Exception as db_error:
            raise DurableStorageError(f"Could not save model usage to PostgreSQL: {db_error}") from db_error

    @staticmethod
    def identity_user_id(auth_subject: str) -> str:
        return "usr_" + hashlib.sha256(auth_subject.encode("utf-8")).hexdigest()[:32]

    def ensure_workspace_for_identity(
        self,
        default_workspace_id: str,
        workspace_name: str,
        auth_subject: str,
        email: str = "",
        display_name: str = "",
    ) -> Dict[str, Any]:
        if not self.postgres_enabled:
            return {
                "user_id": self.identity_user_id(auth_subject),
                "workspace_id": default_workspace_id,
            }
        self.initialize_schema()
        user_id = self.identity_user_id(auth_subject)
        try:
            with self._connect() as connection:
                with connection.cursor() as cursor:
                    cursor.execute(
                        """
                        INSERT INTO app_identities(user_id, auth_subject, email, display_name)
                        VALUES (%s, %s, %s, %s)
                        ON CONFLICT (auth_subject) DO UPDATE SET
                            email = EXCLUDED.email,
                            display_name = EXCLUDED.display_name,
                            updated_at = NOW()
                        """,
                        (user_id, auth_subject, email or None, display_name or None)
                    )
                    cursor.execute(
                        """
                        SELECT workspace_id
                        FROM app_workspace_memberships
                        WHERE user_id = %s
                        ORDER BY created_at
                        """,
                        (user_id,)
                    )
                    memberships = [row["workspace_id"] for row in cursor.fetchall()]
                    if not memberships:
                        cursor.execute(
                            """
                            SELECT owner_user_id
                            FROM app_workspaces
                            WHERE workspace_id = %s
                            """,
                            (default_workspace_id,)
                        )
                        existing_workspace = cursor.fetchone()
                        cursor.execute(
                            """
                            INSERT INTO app_workspaces(workspace_id, name, owner_user_id)
                            VALUES (%s, %s, %s)
                            ON CONFLICT (workspace_id) DO NOTHING
                            """,
                            (default_workspace_id, workspace_name, user_id)
                        )
                        cursor.execute(
                            """
                            INSERT INTO app_workspace_memberships(workspace_id, user_id, role)
                            VALUES (%s, %s, %s)
                            ON CONFLICT (workspace_id, user_id) DO NOTHING
                            """,
                            (
                                default_workspace_id,
                                user_id,
                                "viewer" if existing_workspace else "owner",
                            )
                        )
                        memberships = [default_workspace_id]
                    return {"user_id": user_id, "workspace_id": memberships[0]}
        except Exception as db_error:
            raise DurableStorageError(f"Could not provision workspace identity: {db_error}") from db_error

    def list_user_workspaces(self, user_id: str) -> List[Dict[str, Any]]:
        if not self.postgres_read_enabled:
            return []
        self.initialize_schema()
        try:
            with self._connect() as connection:
                with connection.cursor() as cursor:
                    cursor.execute(
                        """
                        SELECT w.workspace_id, w.name, m.role
                        FROM app_workspace_memberships AS m
                        JOIN app_workspaces AS w ON w.workspace_id = m.workspace_id
                        WHERE m.user_id = %s
                        ORDER BY w.name
                        """,
                        (user_id,)
                    )
                    return [dict(row) for row in cursor.fetchall()]
        except Exception as db_error:
            raise DurableStorageError(f"Could not list user workspaces: {db_error}") from db_error

    def get_workspace_role(self, workspace_id: str, user_id: str) -> str:
        if not self.postgres_read_enabled:
            return "viewer"
        self.initialize_schema()
        try:
            with self._connect() as connection:
                with connection.cursor() as cursor:
                    cursor.execute(
                        """
                        SELECT role
                        FROM app_workspace_memberships
                        WHERE workspace_id = %s AND user_id = %s
                        """,
                        (workspace_id, user_id)
                    )
                    row = cursor.fetchone()
                    return row["role"] if row and row["role"] in {"owner", "admin", "editor", "viewer"} else "viewer"
        except Exception as db_error:
            raise DurableStorageError(f"Could not load workspace role: {db_error}") from db_error

    def list_workspace_members(self, workspace_id: str) -> List[Dict[str, Any]]:
        if not self.postgres_read_enabled:
            return []
        self.initialize_schema()
        try:
            with self._connect() as connection:
                with connection.cursor() as cursor:
                    cursor.execute(
                        """
                        SELECT m.user_id, i.auth_subject, i.email, i.display_name, m.role
                        FROM app_workspace_memberships AS m
                        JOIN app_identities AS i ON i.user_id = m.user_id
                        WHERE m.workspace_id = %s
                        ORDER BY CASE m.role
                            WHEN 'owner' THEN 0
                            WHEN 'admin' THEN 1
                            WHEN 'editor' THEN 2
                            ELSE 3
                        END, COALESCE(i.email, i.auth_subject)
                        """,
                        (workspace_id,)
                    )
                    return [dict(row) for row in cursor.fetchall()]
        except Exception as db_error:
            raise DurableStorageError(f"Could not list workspace members: {db_error}") from db_error

    def add_workspace_member(
        self,
        workspace_id: str,
        auth_subject: str,
        email: str = "",
        display_name: str = "",
        role: str = "viewer",
    ) -> str:
        if role not in {"owner", "admin", "editor", "viewer"}:
            raise DurableStorageError("Unknown workspace role.")
        if role == "owner":
            raise DurableStorageError("The owner role is assigned only when a workspace is created.")
        if not self.postgres_enabled:
            raise DurableStorageError("PostgreSQL workspace memberships are not enabled.")
        self.initialize_schema()
        user_id = self.identity_user_id(auth_subject)
        try:
            with self._connect() as connection:
                with connection.cursor() as cursor:
                    cursor.execute(
                        """
                        INSERT INTO app_identities(user_id, auth_subject, email, display_name)
                        VALUES (%s, %s, %s, %s)
                        ON CONFLICT (auth_subject) DO UPDATE SET
                            email = EXCLUDED.email,
                            display_name = EXCLUDED.display_name,
                            updated_at = NOW()
                        """,
                        (user_id, auth_subject, email or None, display_name or None)
                    )
                    cursor.execute(
                        """
                        INSERT INTO app_workspace_memberships(workspace_id, user_id, role)
                        VALUES (%s, %s, %s)
                        ON CONFLICT (workspace_id, user_id) DO UPDATE SET
                            updated_at = NOW()
                        """,
                        (workspace_id, user_id, role)
                    )
            return user_id
        except Exception as db_error:
            raise DurableStorageError(f"Could not add workspace member: {db_error}") from db_error

    def set_workspace_member_role(self, workspace_id: str, user_id: str, role: str) -> None:
        if role not in {"owner", "admin", "editor", "viewer"}:
            raise DurableStorageError("Unknown workspace role.")
        if role == "owner":
            raise DurableStorageError("The owner role is assigned only when a workspace is created.")
        if not self.postgres_enabled:
            raise DurableStorageError("PostgreSQL workspace memberships are not enabled.")
        self.initialize_schema()
        try:
            with self._connect() as connection:
                with connection.cursor() as cursor:
                    cursor.execute(
                        """
                        UPDATE app_workspace_memberships
                        SET role = %s, updated_at = NOW()
                        WHERE workspace_id = %s
                          AND user_id = %s
                          AND NOT (role = 'owner' AND %s <> 'owner')
                        """,
                        (role, workspace_id, user_id, role)
                    )
                    if cursor.rowcount != 1:
                        raise DurableStorageError("The owner role cannot be demoted or the member was not found.")
        except DurableStorageError:
            raise
        except Exception as db_error:
            raise DurableStorageError(f"Could not update workspace role: {db_error}") from db_error

    def _get_r2_client(self):
        if not self.r2_enabled:
            raise DurableStorageError("R2 storage is not fully configured.")
        if self._r2_client is None:
            try:
                import boto3
            except ImportError as error:
                raise DurableStorageError("Install boto3 to use Cloudflare R2 storage.") from error
            self._r2_client = boto3.client(
                "s3",
                endpoint_url=self.r2_endpoint_url,
                aws_access_key_id=self.r2_access_key_id,
                aws_secret_access_key=self.r2_secret_access_key,
                region_name=self.r2_region,
            )
        return self._r2_client

    def object_key(self, workspace_id: str, collection_name: str, kind: str, file_name: str) -> str:
        return "/".join(
            safe_object_part(value)
            for value in (workspace_id, collection_name, kind, file_name)
        )

    def put_bytes(
        self,
        object_key: str,
        data: bytes,
        content_type: str = "application/octet-stream",
        workspace_id: str = "",
        collection_name: str = "",
        object_kind: str = "source",
    ) -> str:
        client = self._get_r2_client()
        checksum = hashlib.sha256(data).hexdigest()
        client.put_object(
            Bucket=self.r2_bucket_name,
            Key=object_key,
            Body=data,
            ContentType=content_type,
            Metadata={"sha256": checksum},
        )
        if self.postgres_enabled:
            self.initialize_schema()
            with self._connect() as connection:
                with connection.cursor() as cursor:
                    cursor.execute(
                        """
                        INSERT INTO app_objects(object_key, workspace_id, collection_name, object_kind, checksum, size_bytes)
                        VALUES (%s, %s, %s, %s, %s, %s)
                        ON CONFLICT (object_key) DO UPDATE SET checksum = EXCLUDED.checksum, size_bytes = EXCLUDED.size_bytes
                        """,
                        (object_key, workspace_id, collection_name, object_kind, checksum, len(data))
                    )
        return object_key

    def put_file(
        self,
        object_key: str,
        file_path: str,
        content_type: str = "application/octet-stream",
        workspace_id: str = "",
        collection_name: str = "",
        object_kind: str = "export",
    ) -> str:
        with open(file_path, "rb") as file:
            return self.put_bytes(
                object_key,
                file.read(),
                content_type=content_type,
                workspace_id=workspace_id,
                collection_name=collection_name,
                object_kind=object_kind,
            )

    def get_bytes(self, object_key: str) -> bytes:
        client = self._get_r2_client()
        response = client.get_object(Bucket=self.r2_bucket_name, Key=object_key)
        return response["Body"].read()
