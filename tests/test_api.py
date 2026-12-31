import json

from fastapi.testclient import TestClient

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
