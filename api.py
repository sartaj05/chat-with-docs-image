"""Versioned, API-key protected REST surface for trusted integrations."""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import threading
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Dict, Iterator, List, Literal, Optional

import streamlit as st
from fastapi import Depends, FastAPI, HTTPException, Query, status
from fastapi.security import APIKeyHeader
from pydantic import BaseModel, Field

import app as streamlit_app
from chat_with_docs.security_controls import SlidingWindowRateLimiter


API_VERSION = "v1"
API_KEY_HEADER = APIKeyHeader(name="X-API-Key", auto_error=False)
_workspace_lock = threading.RLock()
_rate_limit = SlidingWindowRateLimiter(
    max(1, int(os.getenv("API_RATE_LIMIT_PER_MINUTE", "60") or 60)),
    60,
)


@dataclass(frozen=True)
class ApiPrincipal:
    key_digest: str
    username: str
    workspace_id: str
    role: str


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


def _parse_api_keys() -> List[ApiPrincipal]:
    """Parse API_KEYS_JSON without persisting or logging secret values.

    Format:
    {"raw-api-key": {"username": "alice", "workspace_id": "alice", "role": "viewer"}}
    """

    raw = os.getenv("API_KEYS_JSON", "").strip()
    if not raw:
        return []
    try:
        records = json.loads(raw)
    except json.JSONDecodeError:
        return []
    if not isinstance(records, dict):
        return []
    principals = []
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
    if not _rate_limit.allow(principal.key_digest):
        raise HTTPException(status_code=status.HTTP_429_TOO_MANY_REQUESTS, detail="API rate limit exceeded.")
    return principal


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
    description="Secure workspace-scoped search, summaries, and document chat.",
    version=API_VERSION,
    docs_url="/docs",
    redoc_url="/redoc",
    openapi_url="/openapi.json",
)


@app_api.get("/api/v1/health", tags=["operations"])
def api_health() -> Dict[str, str]:
    return {"status": "ok", "version": API_VERSION}


@app_api.get("/api/v1/me", tags=["workspace"])
def current_identity(principal: ApiPrincipal = Depends(authenticate_api_key)) -> Dict[str, str]:
    return {
        "username": principal.username,
        "workspace_id": principal.workspace_id,
        "role": principal.role,
        "api_version": API_VERSION,
    }


@app_api.get("/api/v1/collections", tags=["workspace"])
def collections(principal: ApiPrincipal = Depends(authenticate_api_key)) -> Dict[str, Any]:
    with _workspace_context(principal):
        return {"workspace_id": principal.workspace_id, "collections": streamlit_app.list_collections()}


@app_api.get("/api/v1/collections/{collection}/documents", tags=["documents"])
def collection_documents(
    collection: str,
    limit: int = Query(default=100, ge=1, le=1000),
    principal: ApiPrincipal = Depends(authenticate_api_key),
) -> Dict[str, Any]:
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
                },
            )
            item["chunks"] += 1
        return {
            "workspace_id": principal.workspace_id,
            "collection": clean_collection,
            "documents": list(files.values())[:limit],
        }


@app_api.post("/api/v1/search", response_model=SearchResponse, tags=["search"])
def search(request: SearchRequest, principal: ApiPrincipal = Depends(authenticate_api_key)) -> SearchResponse:
    clean_collection = _ensure_scope(principal, request.collection, request.scope)
    search_mode = streamlit_app.SEARCH_ALL_COLLECTIONS if request.scope == "workspace" else streamlit_app.SEARCH_CURRENT_COLLECTION
    with _workspace_context(principal):
        try:
            documents = streamlit_app.search_documents(
                clean_collection,
                request.query,
                search_mode,
                k=request.limit,
                filters=request.filters,
            )
        except Exception as error:
            raise HTTPException(status_code=503, detail=f"Search unavailable: {error}") from error
    return SearchResponse(
        workspace_id=principal.workspace_id,
        query=request.query,
        results=[_source_result(document, clean_collection) for document in documents],
    )


@app_api.post("/api/v1/summaries", response_model=AnswerResponse, tags=["AI"])
def summary(request: SummaryRequest, principal: ApiPrincipal = Depends(authenticate_api_key)) -> AnswerResponse:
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
