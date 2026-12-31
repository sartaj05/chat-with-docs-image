"""Versioned, API-key protected REST surface for trusted integrations."""

from __future__ import annotations

import hashlib
import hmac
import io
import json
import os
import threading
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Dict, Iterator, List, Literal, Optional

import streamlit as st
from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, Query, Request, UploadFile, status
from fastapi.security import APIKeyHeader
from pydantic import BaseModel, Field
from starlette.datastructures import Headers

import app as streamlit_app
from chat_with_docs.security_controls import SlidingWindowRateLimiter
from chat_with_docs.api_keys import (
    api_key_store_path,
    load_api_key_records,
    resolve_api_key,
    touch_api_key,
    scopes_for_role,
)
from chat_with_docs.resumable_uploads import (
    assemble_session,
    create_session,
    delete_session,
    save_chunk,
)
from chat_with_docs.api_idempotency import (
    get_idempotent_response,
    idempotency_store_path,
    request_fingerprint,
    save_idempotent_response,
)
from chat_with_docs.malware_scan import UploadSecurityError, scan_upload
from chat_with_docs.retention_policies import set_legal_hold
from chat_with_docs.response_cache import ResponseCache
from chat_with_docs.metrics_registry import increment as increment_metric, snapshot as metrics_snapshot
from chat_with_docs.enterprise_sso import enterprise_sso_status


API_VERSION = "v1"
API_KEY_HEADER = APIKeyHeader(name="X-API-Key", auto_error=False)
_workspace_lock = threading.RLock()
_rate_limit = SlidingWindowRateLimiter(
    max(1, int(os.getenv("API_RATE_LIMIT_PER_MINUTE", "60") or 60)),
    60,
)
_response_cache = ResponseCache(
    ttl_seconds=float(os.getenv("API_RESPONSE_CACHE_TTL_SECONDS", "30") or 30),
    max_entries=int(os.getenv("API_RESPONSE_CACHE_MAX_ENTRIES", "256") or 256),
)


@dataclass(frozen=True)
class ApiPrincipal:
    key_digest: str
    username: str
    workspace_id: str
    role: str
    key_id: str = "env"
    scopes: tuple[str, ...] = ()


class SourceResult(BaseModel):
    collection: str
    file_name: str
    file_type: str = "Unknown"
    chunk: Optional[int] = None
    page: Optional[Any] = None
    content: str
    score: float = 0.0
    citation: str


class SearchRequest(BaseModel):
    collection: str = Field(default="default", min_length=1, max_length=120)
    query: str = Field(min_length=1, max_length=4000)
    limit: int = Field(default=8, ge=1, le=50)
    scope: Literal["collection", "workspace"] = "collection"
    filters: Dict[str, Any] = Field(default_factory=dict)
    file_type: Optional[str] = None
    filename_contains: Optional[str] = None
    category: Optional[str] = None
    tag: Optional[str] = None
    date_from: Optional[str] = None
    date_to: Optional[str] = None
    min_size_mb: Optional[float] = Field(default=None, ge=0)
    max_size_mb: Optional[float] = Field(default=None, ge=0)
    min_ocr_confidence: Optional[float] = Field(default=None, ge=0, le=100)
    connector_source: Optional[str] = None
    sort_order: Optional[Literal["Relevance", "Newest first", "Oldest first", "Filename A-Z"]] = None


class SearchResponse(BaseModel):
    workspace_id: str
    query: str
    results: List[SourceResult]


class SummaryRequest(BaseModel):
    collection: str = Field(default="default", min_length=1, max_length=120)
    instruction: str = Field(default="Summarize the key points.", min_length=1, max_length=2000)
    topic: Optional[str] = Field(default=None, max_length=1000)
    length: Literal["short", "medium", "long"] = "short"
    scope: Literal["collection", "workspace"] = "collection"


class ChatRequest(BaseModel):
    collection: str = Field(default="default", min_length=1, max_length=120)
    question: str = Field(min_length=1, max_length=4000)
    scope: Literal["collection", "workspace"] = "collection"


class AnswerResponse(BaseModel):
    workspace_id: str
    answer: str
    sources: List[SourceResult]


class UploadResponse(BaseModel):
    workspace_id: str
    collection: str
    status: Literal["queued", "skipped"]
    job_id: Optional[str] = None
    accepted_files: List[str] = Field(default_factory=list)
    duplicate_files: Dict[str, str] = Field(default_factory=dict)
    message: str


class JobResponse(BaseModel):
    id: str
    workspace_id: str
    collection: str
    status: str
    progress: int = 0
    message: str = ""
    error: Optional[str] = None
    result: Any = None


class JobActionResponse(BaseModel):
    job_id: str
    status: str
    message: str


class ResumableStartRequest(BaseModel):
    file_name: str = Field(min_length=1, max_length=255)
    total_size: int = Field(gt=0)
    content_type: str = Field(default="application/octet-stream", max_length=200)
    chunk_size: int = Field(default=5 * 1024 * 1024, ge=64 * 1024, le=20 * 1024 * 1024)
    checksum_sha256: str = Field(default="", min_length=0, max_length=64)


class ResumableSessionResponse(BaseModel):
    session_id: str
    collection: str
    file_name: str
    chunk_size: int
    total_chunks: int
    received_chunks: int = 0
    status: str = "active"


class ResumableCompleteRequest(BaseModel):
    ai_provider: str = streamlit_app.AI_GEMINI
    ollama_embedding_model: str = "nomic-embed-text"
    layout_aware_ocr: bool = False


class CollectionDocumentsResponse(BaseModel):
    workspace_id: str
    collection: str
    offset: int
    limit: int
    total: int
    has_more: bool
    documents: List[Dict[str, Any]]


class _ApiUpload(io.BytesIO):
    def __init__(self, data: bytes, name: str, content_type: str) -> None:
        super().__init__(data)
        self.name = name
        self.type = content_type or "application/octet-stream"
        self.size = len(data)


def _parse_api_keys() -> List[ApiPrincipal]:
    """Parse API_KEYS_JSON without persisting or logging secret values.

    Format:
    {"raw-api-key": {"username": "alice", "workspace_id": "alice", "role": "viewer"}}
    """

    stored_principals: List[ApiPrincipal] = []
    for record in load_api_key_records(api_key_store_path(), include_revoked=False):
        stored_principals.append(
            ApiPrincipal(
                key_digest=str(record.get("key_digest", "")),
                username=str(record.get("username", "")),
                workspace_id=str(record.get("workspace_id", "")),
                role=str(record.get("role", "viewer")),
                key_id=str(record.get("key_id", "stored")),
                scopes=scopes_for_role(str(record.get("role", "viewer")), record.get("scopes")),
            )
        )
    raw = os.getenv("API_KEYS_JSON", "").strip()
    if not raw:
        return stored_principals
    try:
        records = json.loads(raw)
    except json.JSONDecodeError:
        return stored_principals
    if not isinstance(records, dict):
        return stored_principals
    principals = list(stored_principals)
    for raw_key, details in records.items():
        if not isinstance(details, dict) or not str(raw_key).strip():
            continue
        username = streamlit_app.sanitize_collection_name(str(details.get("username", "")))
        workspace_id = str(details.get("workspace_id", username)).strip()
        role = str(details.get("role", "viewer")).strip().lower()
        if not username or not workspace_id or role not in {"viewer", "editor", "admin", "owner"}:
            continue
        principals.append(
            ApiPrincipal(
                key_digest=hashlib.sha256(str(raw_key).encode("utf-8")).hexdigest(),
                username=username,
                workspace_id=workspace_id,
                role=role,
                key_id=str(details.get("key_id", "env")),
                scopes=scopes_for_role(role, details.get("scopes")),
            )
        )
    return principals


def authenticate_api_key(api_key: Optional[str] = Depends(API_KEY_HEADER)) -> ApiPrincipal:
    if not api_key:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="X-API-Key is required.")
    incoming_digest = hashlib.sha256(api_key.encode("utf-8")).hexdigest()
    principal = next(
        (
            item for item in _parse_api_keys()
            if hmac.compare_digest(item.key_digest, incoming_digest)
        ),
        None,
    )
    if principal is None:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid API key.")
    if principal.key_id != "env":
        stored = resolve_api_key(api_key_store_path(), api_key)
        if stored is None:
            raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid or expired API key.")
        touch_api_key(api_key_store_path(), api_key)
    if not _rate_limit.allow(principal.key_digest):
        raise HTTPException(status_code=status.HTTP_429_TOO_MANY_REQUESTS, detail="API rate limit exceeded.")
    increment_metric("api.auth.success", workspace=principal.workspace_id)
    return principal


def require_scope(principal: ApiPrincipal, scope: str) -> None:
    if scope not in principal.scopes:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=f"API key lacks required scope: {scope}.")


@contextmanager
def _workspace_context(principal: ApiPrincipal) -> Iterator[None]:
    """Serialize legacy app helpers while assigning the authenticated workspace.

    The Streamlit app stores its local workspace identity in session state. API
    requests are serialized around that small compatibility boundary, while
    expensive provider calls happen inside the same protected request context.
    """

    with _workspace_lock:
        keys = ("authenticated_user", "active_workspace_id", "auth_source", "auth_email")
        previous = {key: st.session_state.get(key) for key in keys}
        try:
            st.session_state.authenticated_user = principal.username
            st.session_state.active_workspace_id = principal.workspace_id
            st.session_state.auth_source = "api"
            st.session_state.auth_email = ""
            yield
        finally:
            for key, value in previous.items():
                if value is None:
                    st.session_state.pop(key, None)
                else:
                    st.session_state[key] = value


def _clean_collection(collection: str) -> str:
    clean = streamlit_app.sanitize_collection_name(collection)
    if not clean or clean in {".", ".."}:
        raise HTTPException(status_code=400, detail="Invalid collection name.")
    return clean


def _ensure_scope(principal: ApiPrincipal, collection: str, scope: str) -> str:
    clean_collection = _clean_collection(collection)
    if scope == "collection":
        with _workspace_context(principal):
            if clean_collection not in streamlit_app.list_collections():
                raise HTTPException(status_code=404, detail="Collection not found.")
    return clean_collection


def _source_result(document: Any, fallback_collection: str) -> SourceResult:
    metadata = dict(getattr(document, "metadata", {}) or {})
    collection = str(metadata.get("collection", fallback_collection))
    file_name = str(metadata.get("file_name", "Unknown"))
    label = streamlit_app.build_source_label(metadata)
    score = metadata.get("final_score", 0.0) or 0.0
    try:
        score = float(score)
    except (TypeError, ValueError):
        score = 0.0
    return SourceResult(
        collection=collection,
        file_name=file_name,
        file_type=str(metadata.get("file_type", "Unknown")),
        chunk=metadata.get("chunk"),
        page=metadata.get("page"),
        content=str(getattr(document, "page_content", ""))[:4000],
        score=round(score, 4),
        citation=label,
    )


app_api = FastAPI(
    title="Chat With Docs API",
    description=(
        "Secure workspace-scoped document upload, background processing, search, "
        "summaries, and document chat."
    ),
    version=API_VERSION,
    docs_url="/docs",
    redoc_url="/redoc",
    openapi_url="/openapi.json",
)


@app_api.get("/api/v1/health", tags=["operations"])
def api_health() -> Dict[str, str]:
    return {"status": "ok", "version": API_VERSION}


@app_api.get("/api/v1/metrics", tags=["operations"])
def api_metrics(principal: ApiPrincipal = Depends(authenticate_api_key)) -> Dict[str, Any]:
    require_scope(principal, "admin:keys")
    return {"workspace_id": principal.workspace_id, "metrics": metrics_snapshot()}


@app_api.get("/api/v1/sso/status", tags=["operations"])
def sso_status(principal: ApiPrincipal = Depends(authenticate_api_key)) -> Dict[str, Any]:
    require_scope(principal, "admin:keys")
    return enterprise_sso_status()


@app_api.get("/api/v1/me", tags=["workspace"])
def current_identity(principal: ApiPrincipal = Depends(authenticate_api_key)) -> Dict[str, Any]:
    require_scope(principal, "documents:read")
    return {
        "username": principal.username,
        "workspace_id": principal.workspace_id,
        "role": principal.role,
        "scopes": list(principal.scopes),
        "api_version": API_VERSION,
    }


@app_api.get("/api/v1/collections", tags=["workspace"])
def collections(principal: ApiPrincipal = Depends(authenticate_api_key)) -> Dict[str, Any]:
    require_scope(principal, "documents:read")
    with _workspace_context(principal):
        return {"workspace_id": principal.workspace_id, "collections": streamlit_app.list_collections()}


@app_api.get(
    "/api/v1/collections/{collection}/documents",
    response_model=CollectionDocumentsResponse,
    tags=["documents"],
)
def collection_documents(
    collection: str,
    offset: int = Query(default=0, ge=0),
    limit: int = Query(default=100, ge=1, le=1000),
    file_type: Optional[str] = Query(default=None),
    filename_contains: Optional[str] = Query(default=None),
    category: Optional[str] = Query(default=None),
    tag: Optional[str] = Query(default=None),
    date_from: Optional[str] = Query(default=None),
    date_to: Optional[str] = Query(default=None),
    sort_order: Literal["Newest first", "Oldest first", "Filename A-Z"] = Query(default="Filename A-Z"),
    principal: ApiPrincipal = Depends(authenticate_api_key),
) -> CollectionDocumentsResponse:
    require_scope(principal, "documents:read")
    clean_collection = _ensure_scope(principal, collection, "collection")
    with _workspace_context(principal):
        documents = streamlit_app.load_documents_json(clean_collection)
        files: Dict[str, Dict[str, Any]] = {}
        for document in documents:
            metadata = dict(document.metadata or {})
            file_name = str(metadata.get("file_name", "Unknown"))
            item = files.setdefault(
                file_name,
                {
                    "file_name": file_name,
                    "file_type": str(metadata.get("file_type", "Unknown")),
                    "chunks": 0,
                    "preview": str(document.page_content)[:1000],
                    "category": str(metadata.get("category", "Uncategorized")),
                    "tags": metadata.get("tags", []),
                    "updated_at": str(metadata.get("updated_at", "")),
                    "connector_provider": str(metadata.get("connector_provider", "local")),
                    "ocr_confidence": metadata.get("ocr_confidence"),
                },
            )
            item["chunks"] += 1
        records = list(files.values())
        if file_type:
            records = [item for item in records if item["file_type"].casefold() == file_type.casefold()]
        if filename_contains:
            needle = filename_contains.casefold()
            records = [item for item in records if needle in item["file_name"].casefold()]
        if category:
            records = [item for item in records if item["category"].casefold() == category.casefold()]
        if tag:
            needle = tag.casefold()
            records = [
                item for item in records
                if needle in (
                    [str(item["tags"])]
                    if isinstance(item["tags"], str)
                    else [str(value) for value in item["tags"]]
                )
            ]
        if date_from:
            records = [item for item in records if item["updated_at"][:10] >= date_from]
        if date_to:
            records = [item for item in records if item["updated_at"][:10] <= date_to]
        if sort_order == "Newest first":
            records.sort(key=lambda item: item["updated_at"], reverse=True)
        elif sort_order == "Oldest first":
            records.sort(key=lambda item: item["updated_at"] or "9999-12-31")
        else:
            records.sort(key=lambda item: item["file_name"].casefold())
        total = len(records)
        return CollectionDocumentsResponse(
            workspace_id=principal.workspace_id,
            collection=clean_collection,
            offset=offset,
            limit=limit,
            total=total,
            has_more=offset + limit < total,
            documents=records[offset:offset + limit],
        )


@app_api.post("/api/v1/collections/{collection}/documents/{file_name:path}/legal-hold", tags=["documents"])
def enable_legal_hold(
    collection: str,
    file_name: str,
    principal: ApiPrincipal = Depends(authenticate_api_key),
) -> Dict[str, Any]:
    require_scope(principal, "documents:write")
    clean_collection = _clean_collection(collection)
    with _workspace_context(principal):
        registry = streamlit_app.load_file_metadata(clean_collection)
        if file_name not in registry:
            raise HTTPException(status_code=404, detail="Document not found.")
        registry[file_name] = set_legal_hold(registry[file_name], True, principal.username)
        streamlit_app.save_file_metadata(clean_collection, registry)
    return {"collection": clean_collection, "file_name": file_name, "legal_hold": True}


@app_api.delete("/api/v1/collections/{collection}/documents/{file_name:path}/legal-hold", tags=["documents"])
def disable_legal_hold(
    collection: str,
    file_name: str,
    principal: ApiPrincipal = Depends(authenticate_api_key),
) -> Dict[str, Any]:
    require_scope(principal, "documents:write")
    clean_collection = _clean_collection(collection)
    with _workspace_context(principal):
        registry = streamlit_app.load_file_metadata(clean_collection)
        if file_name not in registry:
            raise HTTPException(status_code=404, detail="Document not found.")
        registry[file_name] = set_legal_hold(registry[file_name], False, principal.username)
        streamlit_app.save_file_metadata(clean_collection, registry)
    return {"collection": clean_collection, "file_name": file_name, "legal_hold": False}


def _job_response(principal: ApiPrincipal, job_id: str) -> JobResponse:
    status_record = streamlit_app.get_job_status(job_id)
    if status_record.get("status") == "unavailable":
        raise HTTPException(status_code=503, detail="Background processing is not configured.")
    if status_record.get("status") == "unknown":
        raise HTTPException(status_code=404, detail="Job not found.")

    meta = status_record.get("meta") or {}
    owner = str(meta.get("workspace_id", ""))
    stored_job = None
    if not owner and streamlit_app.durable_storage.postgres_read_enabled:
        try:
            stored_job = streamlit_app.durable_storage.load_processing_job(job_id)
        except streamlit_app.DurableStorageError:
            stored_job = None
        if stored_job:
            owner = str(stored_job.get("workspace_id", ""))
            meta = {
                **meta,
                "progress": stored_job.get("progress", 0),
                "message": stored_job.get("message", ""),
            }
            status_record = {**status_record, "status": stored_job.get("status", status_record.get("status"))}
    if not owner or not hmac.compare_digest(owner, str(principal.workspace_id)):
        raise HTTPException(status_code=404, detail="Job not found.")
    collection = str(meta.get("collection_name", ""))
    if not collection and stored_job:
        collection = str(stored_job.get("collection_name", ""))
    return JobResponse(
        id=str(status_record.get("id", job_id)),
        workspace_id=owner,
        collection=collection,
        status=str(status_record.get("status", "unknown")),
        progress=int(meta.get("progress", 0) or 0),
        message=str(meta.get("message", "") or ""),
        error=str(status_record.get("error"))[:2000] if status_record.get("error") else None,
        result=status_record.get("result"),
    )


@app_api.post(
    "/api/v1/collections/{collection}/documents/upload",
    response_model=UploadResponse,
    status_code=status.HTTP_202_ACCEPTED,
    tags=["documents"],
)
async def upload_documents(
    collection: str,
    files: List[UploadFile] = File(..., description="PDF, image, DOCX, TXT, CSV, XLSX, or PPTX files"),
    ai_provider: str = Form(default="Gemini Cloud"),
    ollama_embedding_model: str = Form(default="nomic-embed-text"),
    layout_aware_ocr: bool = Form(default=False),
    idempotency_key: Optional[str] = Header(default=None, alias="Idempotency-Key"),
    principal: ApiPrincipal = Depends(authenticate_api_key),
) -> UploadResponse:
    require_scope(principal, "documents:write")
    clean_collection = _clean_collection(collection)
    max_files = max(1, int(os.getenv("API_MAX_UPLOAD_FILES", "10") or 10))
    if not files:
        raise HTTPException(status_code=400, detail="At least one file is required.")
    if len(files) > max_files:
        raise HTTPException(status_code=413, detail=f"A maximum of {max_files} files may be uploaded per request.")
    if ai_provider not in {streamlit_app.AI_GEMINI, streamlit_app.AI_OLLAMA}:
        raise HTTPException(status_code=400, detail="ai_provider must be Gemini Cloud or Ollama Offline.")
    if not streamlit_app.queue_storage_ready():
        raise HTTPException(
            status_code=503,
            detail="Background uploads require REDIS_URL, PostgreSQL, and complete R2 configuration.",
        )

    uploads: List[_ApiUpload] = []
    try:
        for incoming in files:
            file_name = os.path.basename(str(incoming.filename or "")).strip()
            if not file_name:
                raise HTTPException(status_code=400, detail="Every uploaded file needs a filename.")
            data = await incoming.read(streamlit_app.MAX_UPLOAD_SIZE_BYTES + 1)
            if len(data) > streamlit_app.MAX_UPLOAD_SIZE_BYTES:
                raise HTTPException(status_code=413, detail=f"{file_name} exceeds the upload size limit.")
            uploads.append(_ApiUpload(data, file_name, incoming.content_type or ""))
    finally:
        for incoming in files:
            await incoming.close()

    validation_errors = streamlit_app.validate_uploaded_files(uploads)
    if validation_errors:
        raise HTTPException(status_code=400, detail=validation_errors)
    try:
        for upload in uploads:
            scan_upload(upload.name, upload.getvalue())
    except UploadSecurityError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error

    clean_idempotency_key = str(idempotency_key or "").strip()
    if clean_idempotency_key:
        if len(clean_idempotency_key) > 200:
            raise HTTPException(status_code=400, detail="Idempotency-Key is too long.")
        fingerprint = request_fingerprint({
            "workspace_id": principal.workspace_id,
            "collection": clean_collection,
            "provider": ai_provider,
            "embedding_model": ollama_embedding_model,
            "layout_aware_ocr": layout_aware_ocr,
            "files": [
                {
                    "name": upload.name,
                    "size": upload.size,
                    "sha256": streamlit_app.sha256_bytes(upload.getvalue()),
                }
                for upload in uploads
            ],
        })
        try:
            existing_response = get_idempotent_response(
                idempotency_store_path(),
                key=clean_idempotency_key,
                workspace_id=principal.workspace_id,
                fingerprint=fingerprint,
            )
        except ValueError as error:
            raise HTTPException(status_code=409, detail=str(error)) from error
        if existing_response:
            return UploadResponse(**existing_response)
    else:
        fingerprint = ""

    with _workspace_context(principal):
        duplicate_files = streamlit_app.find_duplicate_uploaded_files(clean_collection, uploads)
        selected = [upload for upload in uploads if upload.name not in duplicate_files]
        if not selected:
            response = UploadResponse(
                workspace_id=principal.workspace_id,
                collection=clean_collection,
                status="skipped",
                duplicate_files=duplicate_files,
                message="All uploaded files were already indexed; no job was queued.",
            )
            if clean_idempotency_key:
                save_idempotent_response(
                    idempotency_store_path(),
                    key=clean_idempotency_key,
                    workspace_id=principal.workspace_id,
                    fingerprint=fingerprint,
                    response=response.model_dump(),
                )
            return response
        try:
            streamlit_app.durable_storage.enforce_upload_quota(
                principal.workspace_id,
                incoming_bytes=sum(upload.size for upload in selected),
                incoming_jobs=1,
            )
        except streamlit_app.QuotaExceeded as error:
            raise HTTPException(status_code=413, detail=str(error)) from error

        queued_files = []
        try:
            for upload in selected:
                object_key = streamlit_app.persist_uploaded_source(upload, clean_collection)
                if not object_key:
                    raise streamlit_app.DurableStorageError(f"Could not stage {upload.name} in object storage.")
                queued_files.append({
                    "name": upload.name,
                    "content_type": upload.type,
                    "size": upload.size,
                    "object_key": object_key,
                })
            job_id = streamlit_app.enqueue_document_processing({
                "workspace_id": principal.workspace_id,
                "collection_name": clean_collection,
                "files": queued_files,
                "ai_provider": ai_provider,
                "ollama_embedding_model": ollama_embedding_model.strip()[:120],
                "layout_aware_ocr": bool(layout_aware_ocr),
            })
        except (streamlit_app.DurableStorageError, RuntimeError) as error:
            raise HTTPException(status_code=503, detail=f"Could not queue document processing: {error}") from error

        try:
            streamlit_app.durable_storage.save_processing_job(
                job_id,
                principal.workspace_id,
                clean_collection,
                "queued",
                progress=0,
                message="Waiting for a document worker.",
            )
        except streamlit_app.DurableStorageError:
            # RQ remains the source of truth when a status mirror is briefly unavailable.
            pass
        try:
            streamlit_app.audit_event(
                "api_documents_queued",
                username=principal.username,
                target=clean_collection,
                details={"job_id": job_id, "file_count": len(queued_files)},
            )
        except Exception:
            pass

    response = UploadResponse(
        workspace_id=principal.workspace_id,
        collection=clean_collection,
        status="queued",
        job_id=job_id,
        accepted_files=[upload.name for upload in selected],
        duplicate_files=duplicate_files,
        message="Files accepted and queued for background processing.",
    )
    if clean_idempotency_key:
        save_idempotent_response(
            idempotency_store_path(),
            key=clean_idempotency_key,
            workspace_id=principal.workspace_id,
            fingerprint=fingerprint,
            response=response.model_dump(),
        )
    return response


@app_api.post(
    "/api/v1/collections/{collection}/uploads/resumable",
    response_model=ResumableSessionResponse,
    status_code=status.HTTP_201_CREATED,
    tags=["documents"],
)
def start_resumable_upload(
    collection: str,
    request: ResumableStartRequest,
    principal: ApiPrincipal = Depends(authenticate_api_key),
) -> ResumableSessionResponse:
    require_scope(principal, "documents:write")
    clean_collection = _clean_collection(collection)
    if request.total_size > streamlit_app.MAX_UPLOAD_SIZE_BYTES:
        raise HTTPException(status_code=413, detail="File exceeds the upload size limit.")
    file_name = os.path.basename(request.file_name).strip()
    if not file_name:
        raise HTTPException(status_code=400, detail="A valid filename is required.")
    upload_probe = _ApiUpload(b"x", file_name, request.content_type)
    if streamlit_app.validate_uploaded_files([upload_probe]):
        # Size validation already happened above; this keeps extension validation
        # identical to the regular multipart endpoint.
        errors = streamlit_app.validate_uploaded_files([_ApiUpload(b"x", file_name, request.content_type)])
        raise HTTPException(status_code=400, detail=errors)
    if not streamlit_app.queue_storage_ready():
        raise HTTPException(
            status_code=503,
            detail="Background uploads require REDIS_URL, PostgreSQL, and complete R2 configuration.",
        )
    try:
        metadata = create_session(
            workspace_id=principal.workspace_id,
            collection=clean_collection,
            file_name=file_name,
            total_size=request.total_size,
            content_type=request.content_type,
            chunk_size=request.chunk_size,
            checksum_sha256=request.checksum_sha256,
        )
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    return ResumableSessionResponse(
        session_id=metadata["session_id"],
        collection=clean_collection,
        file_name=file_name,
        chunk_size=metadata["chunk_size"],
        total_chunks=metadata["total_chunks"],
    )


@app_api.put("/api/v1/uploads/resumable/{session_id}/chunks/{chunk_index}", tags=["documents"])
async def upload_resumable_chunk(
    session_id: str,
    chunk_index: int,
    request: Request,
    principal: ApiPrincipal = Depends(authenticate_api_key),
) -> Dict[str, Any]:
    require_scope(principal, "documents:write")
    data = await request.body()
    if not data:
        raise HTTPException(status_code=400, detail="Chunk body cannot be empty.")
    try:
        return save_chunk(session_id, principal.workspace_id, chunk_index, data)
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error


@app_api.post(
    "/api/v1/uploads/resumable/{session_id}/complete",
    response_model=UploadResponse,
    status_code=status.HTTP_202_ACCEPTED,
    tags=["documents"],
)
async def complete_resumable_upload(
    session_id: str,
    request: Optional[ResumableCompleteRequest] = None,
    principal: ApiPrincipal = Depends(authenticate_api_key),
) -> UploadResponse:
    require_scope(principal, "documents:write")
    try:
        metadata, data = assemble_session(session_id, principal.workspace_id)
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    try:
        request = request or ResumableCompleteRequest()
        incoming = UploadFile(
            file=io.BytesIO(data),
            filename=metadata["file_name"],
            headers=Headers({"content-type": metadata.get("content_type", "application/octet-stream")}),
        )
        provider = request.ai_provider
        if provider not in {streamlit_app.AI_GEMINI, streamlit_app.AI_OLLAMA}:
            raise HTTPException(status_code=400, detail="ai_provider must be Gemini Cloud or Ollama Offline.")
        result = await upload_documents(
            metadata["collection"],
            [incoming],
            ai_provider=provider,
            ollama_embedding_model=request.ollama_embedding_model,
            layout_aware_ocr=request.layout_aware_ocr,
            principal=principal,
        )
        return result
    finally:
        delete_session(session_id, principal.workspace_id)


@app_api.delete("/api/v1/uploads/resumable/{session_id}", tags=["documents"])
def abort_resumable_upload(
    session_id: str,
    principal: ApiPrincipal = Depends(authenticate_api_key),
) -> Dict[str, Any]:
    require_scope(principal, "documents:write")
    if not delete_session(session_id, principal.workspace_id):
        raise HTTPException(status_code=404, detail="Upload session not found.")
    return {"session_id": session_id, "status": "aborted"}


@app_api.get("/api/v1/jobs/{job_id}", response_model=JobResponse, tags=["jobs"])
def job_status(job_id: str, principal: ApiPrincipal = Depends(authenticate_api_key)) -> JobResponse:
    require_scope(principal, "jobs:read")
    return _job_response(principal, job_id)


@app_api.post("/api/v1/jobs/{job_id}/retry", response_model=JobActionResponse, tags=["jobs"])
def retry_job(job_id: str, principal: ApiPrincipal = Depends(authenticate_api_key)) -> JobActionResponse:
    require_scope(principal, "jobs:control")
    current = _job_response(principal, job_id)
    if current.status not in {"failed"}:
        raise HTTPException(status_code=409, detail="Only failed document jobs can be retried.")
    try:
        new_job_id = streamlit_app.retry_document_processing(job_id)
    except RuntimeError as error:
        raise HTTPException(status_code=409, detail=str(error)) from error
    return JobActionResponse(
        job_id=new_job_id,
        status="queued",
        message="The failed job was queued again.",
    )


@app_api.post("/api/v1/jobs/{job_id}/cancel", response_model=JobActionResponse, tags=["jobs"])
def cancel_job(job_id: str, principal: ApiPrincipal = Depends(authenticate_api_key)) -> JobActionResponse:
    require_scope(principal, "jobs:control")
    current = _job_response(principal, job_id)
    if current.status not in {"queued", "processing", "started"}:
        raise HTTPException(status_code=409, detail="Only queued or active jobs can be cancelled.")
    try:
        cancelled_id = streamlit_app.cancel_document_processing(job_id)
    except RuntimeError as error:
        raise HTTPException(status_code=409, detail=str(error)) from error
    return JobActionResponse(
        job_id=cancelled_id,
        status="cancelled",
        message="Document processing job cancelled.",
    )


@app_api.post("/api/v1/search", response_model=SearchResponse, tags=["search"])
def search(request: SearchRequest, principal: ApiPrincipal = Depends(authenticate_api_key)) -> SearchResponse:
    require_scope(principal, "documents:read")
    cache_key = _response_cache.key("search", principal.workspace_id, request.model_dump())
    cached = _response_cache.get(cache_key)
    if cached is not None:
        return SearchResponse(**cached)
    clean_collection = _ensure_scope(principal, request.collection, request.scope)
    search_mode = streamlit_app.SEARCH_ALL_COLLECTIONS if request.scope == "workspace" else streamlit_app.SEARCH_CURRENT_COLLECTION
    filters = dict(request.filters)
    for key in (
        "file_type", "filename_contains", "category", "tag", "date_from", "date_to",
        "min_size_mb", "max_size_mb", "min_ocr_confidence", "connector_source", "sort_order",
    ):
        value = getattr(request, key)
        if value is not None and value != "":
            filters[key] = value
    with _workspace_context(principal):
        try:
            documents = streamlit_app.search_documents(
                clean_collection,
                request.query,
                search_mode,
                k=request.limit,
                filters=filters,
            )
        except Exception as error:
            raise HTTPException(status_code=503, detail=f"Search unavailable: {error}") from error
    response = SearchResponse(
        workspace_id=principal.workspace_id,
        query=request.query,
        results=[_source_result(document, clean_collection) for document in documents],
    )
    _response_cache.set(cache_key, response.model_dump())
    return response


@app_api.post("/api/v1/summaries", response_model=AnswerResponse, tags=["AI"])
def summary(request: SummaryRequest, principal: ApiPrincipal = Depends(authenticate_api_key)) -> AnswerResponse:
    require_scope(principal, "ai:use")
    clean_collection = _ensure_scope(principal, request.collection, request.scope)
    search_mode = streamlit_app.SEARCH_ALL_COLLECTIONS if request.scope == "workspace" else streamlit_app.SEARCH_CURRENT_COLLECTION
    with _workspace_context(principal):
        answer, documents = streamlit_app.summarize_documents(
            clean_collection,
            request.instruction,
            search_mode,
            topic=request.topic,
            summary_length=request.length,
        )
    if not answer:
        raise HTTPException(status_code=503, detail="Summary unavailable; configure an AI provider and indexed documents.")
    return AnswerResponse(
        workspace_id=principal.workspace_id,
        answer=answer,
        sources=[_source_result(document, clean_collection) for document in documents],
    )


@app_api.post("/api/v1/chat", response_model=AnswerResponse, tags=["AI"])
def chat(request: ChatRequest, principal: ApiPrincipal = Depends(authenticate_api_key)) -> AnswerResponse:
    require_scope(principal, "ai:use")
    clean_collection = _ensure_scope(principal, request.collection, request.scope)
    search_mode = streamlit_app.SEARCH_ALL_COLLECTIONS if request.scope == "workspace" else streamlit_app.SEARCH_CURRENT_COLLECTION
    with _workspace_context(principal):
        answer, documents = streamlit_app.answer_user_question(
            clean_collection,
            request.question,
            search_mode,
        )
    if not answer:
        raise HTTPException(status_code=503, detail="Chat unavailable; configure an AI provider and indexed documents.")
    return AnswerResponse(
        workspace_id=principal.workspace_id,
        answer=answer,
        sources=[_source_result(document, clean_collection) for document in documents],
    )


# Keep the conventional import name for uvicorn: ``uvicorn api:app``.
app = app_api
