import json

from fastapi.testclient import TestClient
from langchain_core.documents import Document

import api


def test_api_health_is_public_and_identity_requires_a_key(monkeypatch):
    monkeypatch.setenv(
        "API_KEYS_JSON",
        json.dumps({"test-key": {"username": "alice", "workspace_id": "workspace-a", "role": "viewer"}}),
    )
    client = TestClient(api.app)

    health = client.get("/api/v1/health")
    assert health.status_code == 200
    assert health.json() == {"status": "ok", "version": "v1"}

    unauthorized = client.get("/api/v1/me")
    assert unauthorized.status_code == 401

    identity = client.get("/api/v1/me", headers={"X-API-Key": "test-key"})
    assert identity.status_code == 200
    assert identity.json()["workspace_id"] == "workspace-a"
    assert identity.json()["role"] == "viewer"
    assert "documents:read" in identity.json()["scopes"]


def test_api_scope_restriction_returns_forbidden(monkeypatch):
    monkeypatch.setenv(
        "API_KEYS_JSON",
        json.dumps({"read-only": {"username": "alice", "workspace_id": "workspace-a", "scopes": ["documents:read"]}}),
    )
    response = TestClient(api.app).post(
        "/api/v1/collections/research/documents/upload",
        headers={"X-API-Key": "read-only"},
        files=[("files", ("notes.txt", b"notes", "text/plain"))],
    )
    assert response.status_code == 403


def test_api_collection_listing_uses_the_api_key_workspace(monkeypatch):
    monkeypatch.setenv(
        "API_KEYS_JSON",
        json.dumps({"test-key": {"username": "alice", "workspace_id": "workspace-a", "role": "viewer"}}),
    )
    observed = {}

    def fake_list_collections():
        observed["username"] = api.streamlit_app.st.session_state.get("authenticated_user")
        observed["workspace_id"] = api.streamlit_app.st.session_state.get("active_workspace_id")
        return ["default", "research"]

    monkeypatch.setattr(api.streamlit_app, "list_collections", fake_list_collections)
    response = TestClient(api.app).get("/api/v1/collections", headers={"X-API-Key": "test-key"})

    assert response.status_code == 200
    assert response.json()["collections"] == ["default", "research"]
    assert observed == {"username": "alice", "workspace_id": "workspace-a"}
    assert api.streamlit_app.st.session_state.get("authenticated_user") is None


def test_api_collection_documents_support_pagination_and_filters(monkeypatch):
    monkeypatch.setenv(
        "API_KEYS_JSON",
        json.dumps({"test-key": {"username": "alice", "workspace_id": "workspace-a", "role": "viewer"}}),
    )
    monkeypatch.setattr(api.streamlit_app, "list_collections", lambda: ["research"])
    monkeypatch.setattr(
        api.streamlit_app,
        "load_documents_json",
        lambda _collection: [
            Document(page_content="a", metadata={"file_name": "alpha.txt", "file_type": "TXT", "category": "Research", "tags": ["important"], "updated_at": "2026-12-30T10:00:00Z"}),
            Document(page_content="b", metadata={"file_name": "beta.pdf", "file_type": "PDF", "category": "Legal", "tags": ["contract"], "updated_at": "2026-12-31T10:00:00Z"}),
        ],
    )
    response = TestClient(api.app).get(
        "/api/v1/collections/research/documents?offset=0&limit=1&file_type=PDF",
        headers={"X-API-Key": "test-key"},
    )

    assert response.status_code == 200
    assert response.json()["total"] == 1
    assert response.json()["documents"][0]["file_name"] == "beta.pdf"
