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
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from chat_with_docs.production_controls import QuotaConfig, raise_for_quota


class DurableStorageError(RuntimeError):
    """Raised when a configured production storage operation fails."""


DEFAULT_VECTOR_DIMENSIONS = 3072
MAX_VECTOR_DIMENSIONS = 20000


def read_vector_dimensions(value: Optional[str] = None) -> int:
    """Return the configured pgvector dimension, rejecting unsafe values."""
    raw_value = (
        value
        if value is not None
        else os.getenv("VECTOR_DIMENSIONS", str(DEFAULT_VECTOR_DIMENSIONS))
    )
    try:
        dimensions = int(raw_value)
    except (TypeError, ValueError) as error:
        raise DurableStorageError("VECTOR_DIMENSIONS must be a positive integer.") from error
    if not 1 <= dimensions <= MAX_VECTOR_DIMENSIONS:
        raise DurableStorageError(
            f"VECTOR_DIMENSIONS must be between 1 and {MAX_VECTOR_DIMENSIONS}."
        )
    return dimensions


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def vector_literal(
    values: Optional[Sequence[float]],
    expected_dimensions: Optional[int] = None,
) -> Optional[str]:
    if values is None:
        return None
    numeric_values = [float(value) for value in values]
    if expected_dimensions is not None and len(numeric_values) != expected_dimensions:
        raise DurableStorageError(
            "Embedding dimension mismatch: "
            f"received {len(numeric_values)}, expected {expected_dimensions}."
        )
    return "[" + ",".join(str(value) for value in numeric_values) + "]"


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
        self.vector_dimensions = read_vector_dimensions()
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

    @staticmethod
    def _page_keys(documents: Iterable[Dict[str, Any]]) -> set[Tuple[str, str]]:
        page_keys = set()
        for document in documents:
            metadata = document.get("metadata", {}) or {}
            file_name = str(metadata.get("file_name", "Unknown"))
            page = metadata.get("page")
            page_keys.add((file_name, str(page) if page is not None else "__document__"))
        return page_keys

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
        self.apply_migrations()
        self._schema_initialized = True

    def migration_files(self) -> List[Path]:
        """Return ordered SQL migrations shipped with the application."""
        migration_dir = Path(__file__).resolve().parents[1] / "migrations"
        return sorted(migration_dir.glob("*.sql"))

    def apply_migrations(self) -> List[str]:
        """Apply pending SQL migrations in one transaction."""
        if not self.postgres_enabled:
            return []
        migration_files = self.migration_files()
        if not migration_files:
            raise DurableStorageError("No PostgreSQL migration files were found.")
        try:
            with self._connect() as connection:
                with connection.cursor() as cursor:
                    # Prevent two web/worker processes from applying the same
                    # migration concurrently during a rolling deployment.
                    cursor.execute("SELECT pg_advisory_xact_lock(1749382057)")
                    cursor.execute(
                        """
                        CREATE TABLE IF NOT EXISTS schema_migrations (
                            version TEXT PRIMARY KEY,
                            applied_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
                        )
                        """
                    )
                    cursor.execute("SELECT version FROM schema_migrations ORDER BY version")
                    applied = {row["version"] for row in cursor.fetchall()}
                    newly_applied: List[str] = []
                    for migration_file in migration_files:
                        version = migration_file.stem
                        if version in applied:
                            continue
                        migration_sql = migration_file.read_text(encoding="utf-8").replace(
                            "{{VECTOR_DIMENSIONS}}", str(self.vector_dimensions)
                        )
                        cursor.execute(migration_sql)
                        cursor.execute(
                            "INSERT INTO schema_migrations(version) VALUES (%s)",
                            (version,),
                        )
                        newly_applied.append(version)
            return newly_applied
        except Exception as error:
            raise DurableStorageError(f"PostgreSQL migration failed: {error}") from error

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
        self.enforce_collection_quota(workspace_id, collection_name, rows)
        validated_embeddings = [
            vector_literal(embedding, expected_dimensions=self.vector_dimensions)
            for embedding in embedding_values
        ]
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
                        embedding = validated_embeddings[index] if index < len(validated_embeddings) else None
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
        query_vector = vector_literal(query_embedding, expected_dimensions=self.vector_dimensions)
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

    def get_workspace_usage(
        self,
        workspace_id: str,
        exclude_collection: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Return durable usage counters for quota checks and operations views."""
        if not self.postgres_read_enabled:
            return {
                "storage_bytes": 0,
                "document_chunks": 0,
                "pages": 0,
                "active_jobs": 0,
                "gemini_cost_usd_month": 0.0,
            }
        self.initialize_schema()
        collection_clause = ""
        collection_params: List[Any] = []
        if exclude_collection:
            collection_clause = " AND (collection_name IS NULL OR collection_name <> %s)"
            collection_params.append(exclude_collection)
        try:
            with self._connect() as connection:
                with connection.cursor() as cursor:
                    cursor.execute(
                        "SELECT COALESCE(SUM(size_bytes), 0) AS value "
                        "FROM app_objects WHERE workspace_id = %s"
                        + collection_clause,
                        [workspace_id, *collection_params],
                    )
                    storage_bytes = int(cursor.fetchone()["value"] or 0)
                    cursor.execute(
                        "SELECT COUNT(*) AS value FROM app_documents "
                        "WHERE workspace_id = %s" + collection_clause,
                        [workspace_id, *collection_params],
                    )
                    document_chunks = int(cursor.fetchone()["value"] or 0)
                    cursor.execute(
                        """
                        SELECT COUNT(*) AS value
                        FROM (
                            SELECT DISTINCT file_name,
                                COALESCE(metadata->>'page', '__document__') AS page_key
                            FROM app_documents
                            WHERE workspace_id = %s
                        """ + collection_clause + ") AS page_usage",
                        [workspace_id, *collection_params],
                    )
                    pages = int(cursor.fetchone()["value"] or 0)
                    cursor.execute(
                        """
                        SELECT COUNT(*) AS value
                        FROM app_processing_jobs
                        WHERE workspace_id = %s
                          AND status IN ('queued', 'processing')
                        """,
                        (workspace_id,),
                    )
                    active_jobs = int(cursor.fetchone()["value"] or 0)
                    cursor.execute(
                        """
                        SELECT COALESCE(SUM(estimated_cost_usd), 0) AS value
                        FROM app_model_usage
                        WHERE workspace_id = %s
                          AND created_at >= date_trunc('month', NOW())
                        """,
                        (workspace_id,),
                    )
                    monthly_cost = float(cursor.fetchone()["value"] or 0)
                    return {
                        "storage_bytes": storage_bytes,
                        "document_chunks": document_chunks,
                        "pages": pages,
                        "active_jobs": active_jobs,
                        "gemini_cost_usd_month": monthly_cost,
                    }
        except Exception as error:
            raise DurableStorageError(f"Could not calculate workspace usage: {error}") from error

    def enforce_upload_quota(
        self,
        workspace_id: str,
        incoming_bytes: int = 0,
        incoming_jobs: int = 0,
    ) -> Dict[str, Any]:
        if not self.postgres_read_enabled:
            return {}
        usage = self.get_workspace_usage(workspace_id)
        raise_for_quota(
            usage,
            QuotaConfig.from_env(),
            {
                "storage_bytes": max(0, int(incoming_bytes)),
                "active_jobs": max(0, int(incoming_jobs)),
            },
        )
        return usage

    def enforce_collection_quota(
        self,
        workspace_id: str,
        collection_name: str,
        documents: Iterable[Dict[str, Any]],
    ) -> Dict[str, Any]:
        if not self.postgres_read_enabled:
            return {}
        rows = list(documents)
        usage = self.get_workspace_usage(workspace_id, exclude_collection=collection_name)
        projected = {
            "document_chunks": len(rows),
            "pages": len(self._page_keys(rows)),
        }
        raise_for_quota(usage, QuotaConfig.from_env(), projected)
        return usage

    def enforce_model_usage_quota(self, workspace_id: str, additional_cost_usd: float) -> Dict[str, Any]:
        if not self.postgres_read_enabled or additional_cost_usd <= 0:
            return {}
        usage = self.get_workspace_usage(workspace_id)
        raise_for_quota(
            usage,
            QuotaConfig.from_env(),
            {"gemini_cost_usd_month": float(additional_cost_usd)},
        )
        return usage

    def enforce_model_usage_budget(self, workspace_id: str) -> Dict[str, Any]:
        """Block new model calls once the recorded monthly budget is exhausted."""
        if not self.postgres_read_enabled:
            return {}
        usage = self.get_workspace_usage(workspace_id)
        limit = QuotaConfig.from_env().gemini_cost_usd_month
        if limit and float(usage.get("gemini_cost_usd_month", 0) or 0) >= limit:
            raise_for_quota(
                usage,
                QuotaConfig.from_env(),
                {"gemini_cost_usd_month": max(0.01, limit * 0.001)},
            )
        return usage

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

    def save_document_version(
        self,
        workspace_id: str,
        collection_name: str,
        version: Dict[str, Any],
    ) -> None:
        if not self.postgres_enabled:
            return
        self.initialize_schema()
        try:
            with self._connect() as connection:
                with connection.cursor() as cursor:
                    cursor.execute(
                        """
                        INSERT INTO app_document_versions(
                            version_id, workspace_id, collection_name, version_number,
                            reason, document_count, files, documents
                        ) VALUES (%s, %s, %s, %s, %s, %s, %s::jsonb, %s::jsonb)
                        ON CONFLICT (version_id) DO UPDATE SET
                            reason = EXCLUDED.reason,
                            document_count = EXCLUDED.document_count,
                            files = EXCLUDED.files,
                            documents = EXCLUDED.documents
                        """,
                        (
                            version["version_id"],
                            workspace_id,
                            collection_name,
                            int(version.get("version_number", 0)),
                            version.get("reason", "index"),
                            int(version.get("document_count", 0)),
                            json.dumps(version.get("files", []), ensure_ascii=False),
                            json.dumps(version.get("documents", []), ensure_ascii=False),
                        ),
                    )
        except Exception as error:
            raise DurableStorageError(f"Could not save document version to PostgreSQL: {error}") from error

    def load_document_versions(self, workspace_id: str, collection_name: str) -> List[Dict[str, Any]]:
        if not self.postgres_read_enabled:
            return []
        self.initialize_schema()
        try:
            with self._connect() as connection:
                with connection.cursor() as cursor:
                    cursor.execute(
                        """
                        SELECT version_id, version_number, reason, document_count,
                               files, documents, created_at
                        FROM app_document_versions
                        WHERE workspace_id = %s AND collection_name = %s
                        ORDER BY version_number
                        """,
                        (workspace_id, collection_name),
                    )
                    return [
                        {
                            "version_id": row["version_id"],
                            "version_number": row["version_number"],
                            "reason": row["reason"],
                            "document_count": row["document_count"],
                            "files": row["files"] or [],
                            "documents": row["documents"] or [],
                            "created_at": row["created_at"].isoformat() if row["created_at"] else "",
                        }
                        for row in cursor.fetchall()
                    ]
        except Exception as error:
            raise DurableStorageError(f"Could not load document versions from PostgreSQL: {error}") from error

    def save_saved_search(self, workspace_id: str, username: str, record: Dict[str, Any]) -> None:
        if not self.postgres_enabled:
            return
        self.initialize_schema()
        try:
            with self._connect() as connection:
                with connection.cursor() as cursor:
                    cursor.execute(
                        """
                        INSERT INTO app_saved_searches(
                            search_id, workspace_id, username, name, query,
                            filters, collection_name, search_mode
                        ) VALUES (%s, %s, %s, %s, %s, %s::jsonb, %s, %s)
                        ON CONFLICT (search_id) DO UPDATE SET
                            name = EXCLUDED.name,
                            query = EXCLUDED.query,
                            filters = EXCLUDED.filters,
                            collection_name = EXCLUDED.collection_name,
                            search_mode = EXCLUDED.search_mode,
                            updated_at = NOW()
                        """,
                        (
                            record["search_id"],
                            workspace_id,
                            username,
                            record.get("name", ""),
                            record.get("query", ""),
                            json.dumps(record.get("filters", {}), ensure_ascii=False),
                            record.get("collection_name", ""),
                            record.get("search_mode", ""),
                        ),
                    )
        except Exception as error:
            raise DurableStorageError(f"Could not save saved search to PostgreSQL: {error}") from error

    def load_saved_searches(self, workspace_id: str, username: str) -> List[Dict[str, Any]]:
        if not self.postgres_read_enabled:
            return []
        self.initialize_schema()
        try:
            with self._connect() as connection:
                with connection.cursor() as cursor:
                    cursor.execute(
                        """
                        SELECT search_id, name, query, filters, collection_name, search_mode, updated_at
                        FROM app_saved_searches
                        WHERE workspace_id = %s AND (username = %s OR username IS NULL)
                        ORDER BY updated_at DESC
                        """,
                        (workspace_id, username),
                    )
                    return [
                        {
                            "search_id": row["search_id"],
                            "name": row["name"],
                            "query": row["query"],
                            "filters": row["filters"] or {},
                            "collection_name": row["collection_name"],
                            "search_mode": row["search_mode"],
                            "updated_at": row["updated_at"].isoformat() if row["updated_at"] else "",
                        }
                        for row in cursor.fetchall()
                    ]
        except Exception as error:
            raise DurableStorageError(f"Could not load saved searches from PostgreSQL: {error}") from error

    def delete_saved_search(self, workspace_id: str, search_id: str) -> None:
        if not self.postgres_enabled:
            return
        self.initialize_schema()
        with self._connect() as connection:
            with connection.cursor() as cursor:
                cursor.execute(
                    "DELETE FROM app_saved_searches WHERE workspace_id = %s AND search_id = %s",
                    (workspace_id, search_id),
                )

    def save_bookmark(self, workspace_id: str, record: Dict[str, Any]) -> None:
        if not self.postgres_enabled:
            return
        self.initialize_schema()
        try:
            with self._connect() as connection:
                with connection.cursor() as cursor:
                    cursor.execute(
                        """
                        INSERT INTO app_bookmarks(
                            bookmark_id, workspace_id, collection_name, file_name,
                            file_type, page, chunk, label, preview
                        ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
                        ON CONFLICT (bookmark_id) DO UPDATE SET
                            label = EXCLUDED.label,
                            preview = EXCLUDED.preview
                        """,
                        (
                            record["bookmark_id"],
                            workspace_id,
                            record.get("collection_name", ""),
                            record.get("file_name", ""),
                            record.get("file_type", ""),
                            str(record["page"]) if record.get("page") is not None else None,
                            str(record["chunk"]) if record.get("chunk") is not None else None,
                            record.get("label", ""),
                            record.get("preview", ""),
                        ),
                    )
        except Exception as error:
            raise DurableStorageError(f"Could not save bookmark to PostgreSQL: {error}") from error

    def load_bookmarks(self, workspace_id: str) -> List[Dict[str, Any]]:
        if not self.postgres_read_enabled:
            return []
        self.initialize_schema()
        try:
            with self._connect() as connection:
                with connection.cursor() as cursor:
                    cursor.execute(
                        """
                        SELECT bookmark_id, collection_name, file_name, file_type,
                               page, chunk, label, preview, created_at
                        FROM app_bookmarks
                        WHERE workspace_id = %s
                        ORDER BY created_at DESC
                        """,
                        (workspace_id,),
                    )
                    return [
                        {
                            "bookmark_id": row["bookmark_id"],
                            "collection_name": row["collection_name"],
                            "file_name": row["file_name"],
                            "file_type": row["file_type"],
                            "page": row["page"],
                            "chunk": row["chunk"],
                            "label": row["label"],
                            "preview": row["preview"],
                            "created_at": row["created_at"].isoformat() if row["created_at"] else "",
                        }
                        for row in cursor.fetchall()
                    ]
        except Exception as error:
            raise DurableStorageError(f"Could not load bookmarks from PostgreSQL: {error}") from error

    def delete_bookmark(self, workspace_id: str, bookmark_id: str) -> None:
        if not self.postgres_enabled:
            return
        self.initialize_schema()
        with self._connect() as connection:
            with connection.cursor() as cursor:
                cursor.execute(
                    "DELETE FROM app_bookmarks WHERE workspace_id = %s AND bookmark_id = %s",
                    (workspace_id, bookmark_id),
                )

    def save_comparison(self, workspace_id: str, collection_name: str, record: Dict[str, Any]) -> None:
        if not self.postgres_enabled:
            return
        self.initialize_schema()
        try:
            with self._connect() as connection:
                with connection.cursor() as cursor:
                    cursor.execute(
                        """
                        INSERT INTO app_comparisons(
                            comparison_id, workspace_id, collection_name, old_name,
                            new_name, old_sha256, new_sha256, diff_text, summary
                        ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
                        ON CONFLICT (comparison_id) DO UPDATE SET
                            diff_text = EXCLUDED.diff_text,
                            summary = EXCLUDED.summary
                        """,
                        (
                            record["comparison_id"],
                            workspace_id,
                            collection_name,
                            record.get("old_name", ""),
                            record.get("new_name", ""),
                            record.get("old_sha256", ""),
                            record.get("new_sha256", ""),
                            record.get("diff_text", ""),
                            record.get("summary", ""),
                        ),
                    )
        except Exception as error:
            raise DurableStorageError(f"Could not save comparison to PostgreSQL: {error}") from error

    def load_comparisons(self, workspace_id: str, collection_name: str) -> List[Dict[str, Any]]:
        if not self.postgres_read_enabled:
            return []
        self.initialize_schema()
        try:
            with self._connect() as connection:
                with connection.cursor() as cursor:
                    cursor.execute(
                        """
                        SELECT comparison_id, old_name, new_name, old_sha256,
                               new_sha256, diff_text, summary, created_at
                        FROM app_comparisons
                        WHERE workspace_id = %s AND collection_name = %s
                        ORDER BY created_at DESC
                        """,
                        (workspace_id, collection_name),
                    )
                    return [
                        {
                            "comparison_id": row["comparison_id"],
                            "old_name": row["old_name"],
                            "new_name": row["new_name"],
                            "old_sha256": row["old_sha256"],
                            "new_sha256": row["new_sha256"],
                            "diff_text": row["diff_text"],
                            "summary": row["summary"],
                            "created_at": row["created_at"].isoformat() if row["created_at"] else "",
                        }
                        for row in cursor.fetchall()
                    ]
        except Exception as error:
            raise DurableStorageError(f"Could not load comparisons from PostgreSQL: {error}") from error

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
                                sources, search_mode, source_query, thread_id
                            ) VALUES (%s, %s, %s, %s, %s::jsonb, %s, %s, %s)
                            """,
                            (
                                workspace_id,
                                collection_name,
                                item.get("question", ""),
                                item.get("answer", ""),
                                json.dumps(item.get("sources", []), ensure_ascii=False),
                                item.get("search_mode", ""),
                                item.get("source_query", ""),
                                item.get("thread_id", "default"),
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
                        SELECT question, answer, sources, search_mode, source_query, thread_id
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
                            "thread_id": row["thread_id"] or "default",
                        }
                        for row in cursor.fetchall()
                    ]
        except Exception as error:
            raise DurableStorageError(f"Could not load chat history from PostgreSQL: {error}") from error

    def save_chat_threads(self, workspace_id: str, collection_name: str, threads: List[Dict[str, Any]]) -> None:
        if not self.postgres_enabled:
            return
        self.initialize_schema()
        try:
            with self._connect() as connection:
                with connection.cursor() as cursor:
                    cursor.execute(
                        "DELETE FROM app_chat_threads WHERE workspace_id = %s AND collection_name = %s",
                        (workspace_id, collection_name),
                    )
                    for thread in threads:
                        cursor.execute(
                            """
                            INSERT INTO app_chat_threads(
                                thread_id, workspace_id, collection_name, title
                            ) VALUES (%s, %s, %s, %s)
                            """,
                            (
                                thread["thread_id"],
                                workspace_id,
                                collection_name,
                                thread.get("title", "Untitled"),
                            ),
                        )
        except Exception as error:
            raise DurableStorageError(f"Could not save chat threads to PostgreSQL: {error}") from error

    def load_chat_threads(self, workspace_id: str, collection_name: str) -> List[Dict[str, Any]]:
        if not self.postgres_read_enabled:
            return []
        self.initialize_schema()
        try:
            with self._connect() as connection:
                with connection.cursor() as cursor:
                    cursor.execute(
                        """
                        SELECT thread_id, title, created_at
                        FROM app_chat_threads
                        WHERE workspace_id = %s AND collection_name = %s
                        ORDER BY created_at, thread_id
                        """,
                        (workspace_id, collection_name),
                    )
                    return [
                        {
                            "thread_id": row["thread_id"],
                            "title": row["title"],
                            "created_at": row["created_at"].isoformat() if row["created_at"] else "",
                        }
                        for row in cursor.fetchall()
                    ]
        except Exception as error:
            raise DurableStorageError(f"Could not load chat threads from PostgreSQL: {error}") from error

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

    def save_notification(self, workspace_id: str, notification: Dict[str, Any]) -> None:
        if not self.postgres_enabled:
            return
        self.initialize_schema()
        try:
            with self._connect() as connection:
                with connection.cursor() as cursor:
                    if notification.get("dedupe_key"):
                        cursor.execute(
                            """
                            SELECT notification_id FROM app_notifications
                            WHERE workspace_id = %s AND recipient = %s AND dedupe_key = %s
                            """,
                            (workspace_id, notification.get("recipient", ""), notification.get("dedupe_key", "")),
                        )
                        if cursor.fetchone():
                            return
                    cursor.execute(
                        """
                        INSERT INTO app_notifications(
                            notification_id, workspace_id, recipient, kind, title, body, dedupe_key, created_at, read_at
                        ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
                        ON CONFLICT (notification_id) DO NOTHING
                        """,
                        (
                            notification["notification_id"], workspace_id, notification.get("recipient", ""),
                            notification.get("kind", "general"), notification.get("title", "Notification"),
                            notification.get("body", ""), notification.get("dedupe_key", ""),
                            notification.get("created_at"), notification.get("read_at"),
                        ),
                    )
        except Exception as db_error:
            raise DurableStorageError(f"Could not save notification: {db_error}") from db_error

    def load_notifications(
        self,
        workspace_id: str,
        recipient: str,
        include_read: bool = False,
        limit: int = 50,
    ) -> List[Dict[str, Any]]:
        if not self.postgres_read_enabled:
            return []
        self.initialize_schema()
        read_clause = "" if include_read else "AND read_at IS NULL"
        try:
            with self._connect() as connection:
                with connection.cursor() as cursor:
                    cursor.execute(
                        """
                        SELECT notification_id, workspace_id, recipient, kind, title, body,
                               dedupe_key, created_at, read_at
                        FROM app_notifications
                        WHERE workspace_id = %s AND recipient = %s
                        """ + read_clause + """
                        ORDER BY created_at DESC
                        LIMIT %s
                        """,
                        (workspace_id, str(recipient).casefold(), max(1, min(int(limit), 200))),
                    )
                    return [dict(row) for row in cursor.fetchall()]
        except Exception as db_error:
            raise DurableStorageError(f"Could not load notifications: {db_error}") from db_error

    def mark_notification_read(self, workspace_id: str, notification_id: str) -> None:
        if not self.postgres_enabled:
            return
        self.initialize_schema()
        try:
            with self._connect() as connection:
                with connection.cursor() as cursor:
                    cursor.execute(
                        "UPDATE app_notifications SET read_at = NOW() WHERE workspace_id = %s AND notification_id = %s",
                        (workspace_id, notification_id),
                    )
        except Exception as db_error:
            raise DurableStorageError(f"Could not mark notification read: {db_error}") from db_error

    def mark_all_notifications_read(self, workspace_id: str, recipient: str) -> None:
        if not self.postgres_enabled:
            return
        self.initialize_schema()
        try:
            with self._connect() as connection:
                with connection.cursor() as cursor:
                    cursor.execute(
                        "UPDATE app_notifications SET read_at = NOW() WHERE workspace_id = %s AND recipient = %s AND read_at IS NULL",
                        (workspace_id, str(recipient).casefold()),
                    )
        except Exception as db_error:
            raise DurableStorageError(f"Could not mark notifications read: {db_error}") from db_error

    def save_notification_preferences(self, workspace_id: str, recipient: str, preferences: Dict[str, Any]) -> None:
        if not self.postgres_enabled:
            return
        self.initialize_schema()
        try:
            with self._connect() as connection:
                with connection.cursor() as cursor:
                    cursor.execute(
                        """
                        INSERT INTO app_notification_preferences(workspace_id, recipient, preferences)
                        VALUES (%s, %s, %s::jsonb)
                        ON CONFLICT (workspace_id, recipient) DO UPDATE SET
                            preferences = EXCLUDED.preferences, updated_at = NOW()
                        """,
                        (workspace_id, str(recipient).casefold(), json.dumps(preferences or {}, ensure_ascii=False)),
                    )
        except Exception as db_error:
            raise DurableStorageError(f"Could not save notification preferences: {db_error}") from db_error

    def load_notification_preferences(self, workspace_id: str, recipient: str) -> Dict[str, Any]:
        if not self.postgres_read_enabled:
            return {}
        self.initialize_schema()
        try:
            with self._connect() as connection:
                with connection.cursor() as cursor:
                    cursor.execute(
                        "SELECT preferences FROM app_notification_preferences WHERE workspace_id = %s AND recipient = %s",
                        (workspace_id, str(recipient).casefold()),
                    )
                    row = cursor.fetchone()
                    return dict(row["preferences"] or {}) if row else {}
        except Exception as db_error:
            raise DurableStorageError(f"Could not load notification preferences: {db_error}") from db_error

    def save_share_link(self, workspace_id: str, record: Dict[str, Any]) -> None:
        if not self.postgres_enabled:
            return
        self.initialize_schema()
        try:
            with self._connect() as connection:
                with connection.cursor() as cursor:
                    cursor.execute(
                        """
                        INSERT INTO app_share_links(
                            share_id, workspace_id, collection_name, file_name, documents_path,
                            token_hash, permission, created_at, expires_at, revoked,
                            access_count, last_accessed_at
                        ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                        ON CONFLICT (share_id) DO UPDATE SET
                            permission = EXCLUDED.permission, expires_at = EXCLUDED.expires_at,
                            revoked = EXCLUDED.revoked
                        """,
                        (
                            record["share_id"], workspace_id, record.get("collection_name", ""),
                            record.get("file_name", ""), record.get("documents_path", ""),
                            record.get("token_hash", ""), record.get("permission", "view"),
                            record.get("created_at"), record.get("expires_at"), bool(record.get("revoked")),
                            int(record.get("access_count", 0) or 0), record.get("last_accessed_at"),
                        ),
                    )
        except Exception as db_error:
            raise DurableStorageError(f"Could not save share link: {db_error}") from db_error

    def load_share_link_by_token_hash(self, token_hash: str) -> Optional[Dict[str, Any]]:
        if not self.postgres_read_enabled:
            return None
        self.initialize_schema()
        try:
            with self._connect() as connection:
                with connection.cursor() as cursor:
                    cursor.execute("SELECT * FROM app_share_links WHERE token_hash = %s", (token_hash,))
                    row = cursor.fetchone()
                    return dict(row) if row else None
        except Exception as db_error:
            raise DurableStorageError(f"Could not load share link: {db_error}") from db_error

    def list_share_links(
        self,
        workspace_id: str,
        collection_name: str = "",
        file_name: str = "",
        include_expired: bool = False,
    ) -> List[Dict[str, Any]]:
        if not self.postgres_read_enabled:
            return []
        self.initialize_schema()
        clauses = ["workspace_id = %s"]
        parameters: List[Any] = [workspace_id]
        if collection_name:
            clauses.append("collection_name = %s")
            parameters.append(collection_name)
        if file_name:
            clauses.append("file_name = %s")
            parameters.append(file_name)
        if not include_expired:
            clauses.extend(["revoked = FALSE", "expires_at > NOW()"])
        try:
            with self._connect() as connection:
                with connection.cursor() as cursor:
                    cursor.execute(
                        "SELECT * FROM app_share_links WHERE " + " AND ".join(clauses) + " ORDER BY created_at DESC",
                        parameters,
                    )
                    return [dict(row) for row in cursor.fetchall()]
        except Exception as db_error:
            raise DurableStorageError(f"Could not list share links: {db_error}") from db_error

    def revoke_share_link(self, workspace_id: str, share_id: str) -> None:
        if not self.postgres_enabled:
            return
        self.initialize_schema()
        try:
            with self._connect() as connection:
                with connection.cursor() as cursor:
                    cursor.execute(
                        "UPDATE app_share_links SET revoked = TRUE WHERE workspace_id = %s AND share_id = %s",
                        (workspace_id, share_id),
                    )
        except Exception as db_error:
            raise DurableStorageError(f"Could not revoke share link: {db_error}") from db_error

    def record_share_link_access(self, share_id: str, action: str = "view") -> None:
        if not self.postgres_enabled:
            return
        self.initialize_schema()
        try:
            with self._connect() as connection:
                with connection.cursor() as cursor:
                    cursor.execute(
                        "INSERT INTO app_share_link_accesses(share_id, action) VALUES (%s, %s)",
                        (share_id, action or "view"),
                    )
                    cursor.execute(
                        "UPDATE app_share_links SET access_count = access_count + 1, last_accessed_at = NOW() WHERE share_id = %s",
                        (share_id,),
                    )
        except Exception as db_error:
            raise DurableStorageError(f"Could not record share link access: {db_error}") from db_error

    def list_audit_events(
        self,
        workspace_id: str,
        limit: int = 50,
        actor: Optional[str] = None,
        action: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        if not self.postgres_read_enabled:
            return []
        self.initialize_schema()
        clauses = ["workspace_id = %s"]
        parameters: List[Any] = [workspace_id]
        if actor:
            clauses.append("username = %s")
            parameters.append(actor)
        if action:
            clauses.append("action = %s")
            parameters.append(action)
        parameters.append(max(1, min(int(limit), 200)))
        try:
            with self._connect() as connection:
                with connection.cursor() as cursor:
                    cursor.execute(
                        """
                        SELECT username, action, target, details, created_at
                        FROM app_audit_events
                        WHERE """ + " AND ".join(clauses) + """
                        ORDER BY created_at DESC
                        LIMIT %s
                        """,
                        parameters,
                    )
                    return [dict(row) for row in cursor.fetchall()]
        except Exception as db_error:
            raise DurableStorageError(f"Could not list workspace audit events: {db_error}") from db_error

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
        if workspace_id and float(usage.get("estimated_cost_usd", 0) or 0) > 0:
            self.enforce_model_usage_quota(
                workspace_id,
                float(usage.get("estimated_cost_usd", 0) or 0),
            )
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

    def delete_object(self, object_key: str) -> None:
        client = self._get_r2_client()
        client.delete_object(Bucket=self.r2_bucket_name, Key=object_key)

    def _delete_r2_keys(self, object_keys: Iterable[str]) -> int:
        keys = [key for key in object_keys if key]
        if not keys:
            return 0
        client = self._get_r2_client()
        deleted = 0
        for object_key in keys:
            client.delete_object(Bucket=self.r2_bucket_name, Key=object_key)
            deleted += 1
        return deleted

    def delete_collection(self, workspace_id: str, collection_name: str) -> Dict[str, int]:
        """Delete collection rows and their tracked R2 objects."""
        if not self.postgres_enabled:
            return {"documents": 0, "objects": 0, "jobs": 0}
        self.initialize_schema()
        try:
            with self._connect() as connection:
                with connection.cursor() as cursor:
                    cursor.execute(
                        "SELECT object_key FROM app_objects WHERE workspace_id = %s AND collection_name = %s",
                        (workspace_id, collection_name),
                    )
                    object_keys = [row["object_key"] for row in cursor.fetchall()]
                    cursor.execute(
                        "DELETE FROM app_documents WHERE workspace_id = %s AND collection_name = %s",
                        (workspace_id, collection_name),
                    )
                    documents = cursor.rowcount
                    cursor.execute(
                        "DELETE FROM app_file_metadata WHERE workspace_id = %s AND collection_name = %s",
                        (workspace_id, collection_name),
                    )
                    cursor.execute(
                        "DELETE FROM app_chat_messages WHERE workspace_id = %s AND collection_name = %s",
                        (workspace_id, collection_name),
                    )
                    cursor.execute(
                        "DELETE FROM app_answer_feedback WHERE workspace_id = %s AND collection_name = %s",
                        (workspace_id, collection_name),
                    )
                    cursor.execute(
                        "DELETE FROM app_processing_jobs WHERE workspace_id = %s AND collection_name = %s",
                        (workspace_id, collection_name),
                    )
                    jobs = cursor.rowcount
                    cursor.execute(
                        "DELETE FROM app_objects WHERE workspace_id = %s AND collection_name = %s",
                        (workspace_id, collection_name),
                    )
            if object_keys and self.r2_enabled:
                self._delete_r2_keys(object_keys)
            return {"documents": documents, "objects": len(object_keys), "jobs": jobs}
        except DurableStorageError:
            raise
        except Exception as error:
            raise DurableStorageError(f"Could not delete durable collection data: {error}") from error

    def delete_file_objects(self, workspace_id: str, collection_name: str, file_name: str) -> int:
        """Delete source objects referenced by a document file."""
        if not self.postgres_enabled:
            return 0
        self.initialize_schema()
        try:
            with self._connect() as connection:
                with connection.cursor() as cursor:
                    cursor.execute(
                        """
                        SELECT DISTINCT metadata->>'source_object_key' AS object_key
                        FROM app_documents
                        WHERE workspace_id = %s
                          AND collection_name = %s
                          AND file_name = %s
                          AND metadata->>'source_object_key' IS NOT NULL
                        """,
                        (workspace_id, collection_name, file_name),
                    )
                    object_keys = [row["object_key"] for row in cursor.fetchall()]
                    if object_keys:
                        placeholders = ",".join(["%s"] * len(object_keys))
                        cursor.execute(
                            f"DELETE FROM app_objects WHERE object_key IN ({placeholders})",
                            object_keys,
                        )
            if object_keys and self.r2_enabled:
                self._delete_r2_keys(object_keys)
            return len(object_keys)
        except DurableStorageError:
            raise
        except Exception as error:
            raise DurableStorageError(f"Could not delete durable file objects: {error}") from error

    def cleanup_data_lifecycle(
        self,
        export_retention_days: Optional[int] = None,
        job_retention_days: Optional[int] = None,
        usage_retention_days: Optional[int] = None,
        orphan_retention_days: Optional[int] = None,
        orphan_limit: int = 1000,
        dry_run: bool = False,
    ) -> Dict[str, Any]:
        """Apply retention policies and remove old untracked R2 objects."""
        if not self.postgres_enabled:
            return {"status": "skipped", "reason": "PostgreSQL storage is disabled"}
        self.initialize_schema()
        export_days = max(1, int(export_retention_days or os.getenv("RETENTION_EXPORT_DAYS", "30")))
        job_days = max(1, int(job_retention_days or os.getenv("RETENTION_JOB_DAYS", "30")))
        usage_days = max(1, int(usage_retention_days or os.getenv("RETENTION_USAGE_DAYS", "90")))
        orphan_days = max(1, int(orphan_retention_days or os.getenv("RETENTION_ORPHAN_DAYS", "2")))
        now = datetime.now(timezone.utc)
        export_cutoff = now - timedelta(days=export_days)
        job_cutoff = now - timedelta(days=job_days)
        usage_cutoff = now - timedelta(days=usage_days)
        orphan_cutoff = now - timedelta(days=orphan_days)
        try:
            with self._connect() as connection:
                with connection.cursor() as cursor:
                    cursor.execute(
                        """
                        SELECT object_key
                        FROM app_objects
                        WHERE object_kind IN ('export', 'preview')
                          AND created_at < %s
                        """,
                        (export_cutoff,),
                    )
                    expired_object_keys = [row["object_key"] for row in cursor.fetchall()]
                    cursor.execute(
                        """
                        SELECT COUNT(*) AS value
                        FROM app_processing_jobs
                        WHERE status IN ('completed', 'failed', 'cancelled')
                          AND updated_at < %s
                        """,
                        (job_cutoff,),
                    )
                    old_jobs = int(cursor.fetchone()["value"] or 0)
                    cursor.execute(
                        """
                        SELECT COUNT(*) AS value
                        FROM app_model_usage
                        WHERE created_at < %s
                        """,
                        (usage_cutoff,),
                    )
                    old_usage = int(cursor.fetchone()["value"] or 0)
                    if not dry_run:
                        if expired_object_keys:
                            placeholders = ",".join(["%s"] * len(expired_object_keys))
                            cursor.execute(
                                f"DELETE FROM app_objects WHERE object_key IN ({placeholders})",
                                expired_object_keys,
                            )
                        cursor.execute(
                            """
                            DELETE FROM app_processing_jobs
                            WHERE status IN ('completed', 'failed', 'cancelled')
                              AND updated_at < %s
                            """,
                            (job_cutoff,),
                        )
                        cursor.execute("DELETE FROM app_model_usage WHERE created_at < %s", (usage_cutoff,))

            deleted_expired_objects = 0
            if expired_object_keys and self.r2_enabled and not dry_run:
                deleted_expired_objects = self._delete_r2_keys(expired_object_keys)

            orphan_keys: List[str] = []
            if self.r2_enabled:
                with self._connect() as connection:
                    with connection.cursor() as cursor:
                        cursor.execute("SELECT object_key FROM app_objects")
                        tracked_keys = {row["object_key"] for row in cursor.fetchall()}
                client = self._get_r2_client()
                paginator = client.get_paginator("list_objects_v2")
                for page in paginator.paginate(Bucket=self.r2_bucket_name):
                    for item in page.get("Contents", []):
                        if len(orphan_keys) >= max(1, int(orphan_limit)):
                            break
                        last_modified = item.get("LastModified")
                        if item.get("Key") not in tracked_keys and last_modified and last_modified < orphan_cutoff:
                            orphan_keys.append(item["Key"])
                    if len(orphan_keys) >= max(1, int(orphan_limit)):
                        break
            deleted_orphans = 0
            if orphan_keys and not dry_run:
                deleted_orphans = self._delete_r2_keys(orphan_keys)
            return {
                "status": "dry_run" if dry_run else "completed",
                "expired_objects": len(expired_object_keys),
                "expired_objects_deleted": deleted_expired_objects,
                "old_jobs": old_jobs,
                "old_usage_records": old_usage,
                "orphan_objects": len(orphan_keys),
                "orphan_objects_deleted": deleted_orphans,
                "retention_days": {
                    "exports": export_days,
                    "jobs": job_days,
                    "usage": usage_days,
                    "orphans": orphan_days,
                },
            }
        except DurableStorageError:
            raise
        except Exception as error:
            raise DurableStorageError(f"Could not clean up durable data: {error}") from error
