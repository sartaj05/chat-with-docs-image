import json

import pytest
from fastapi.testclient import TestClient

import api


@pytest.fixture
def tenant_client(monkeypatch):
    monkeypatch.setenv(
        "API_KEYS_JSON",
        json.dumps(
            {
                "alice-key": {"username": "alice", "workspace_id": "workspace-a", "role": "viewer"},
                "bob-key": {"username": "bob", "workspace_id": "workspace-b", "role": "viewer"},
            }
        ),
    )
    return TestClient(api.app)


def test_collection_requests_cannot_switch_workspace(tenant_client, monkeypatch):
    observed = []

    def fake_list_collections():
        observed.append(api.streamlit_app.st.session_state.get("active_workspace_id"))
        return [api.streamlit_app.st.session_state.get("active_workspace_id")]

    monkeypatch.setattr(api.streamlit_app, "list_collections", fake_list_collections)
    alice = tenant_client.get("/api/v1/collections", headers={"X-API-Key": "alice-key"})
    bob = tenant_client.get("/api/v1/collections", headers={"X-API-Key": "bob-key"})

    assert alice.json()["workspace_id"] == "workspace-a"
    assert bob.json()["workspace_id"] == "workspace-b"
    assert observed == ["workspace-a", "workspace-b"]
    assert api.streamlit_app.st.session_state.get("active_workspace_id") is None


def test_job_status_hides_a_job_owned_by_another_workspace(tenant_client, monkeypatch):
    monkeypatch.setattr(
        api.streamlit_app,
        "get_job_status",
        lambda _job_id: {"id": "job-a", "status": "completed", "meta": {"workspace_id": "workspace-a"}},
    )
    response = tenant_client.get("/api/v1/jobs/job-a", headers={"X-API-Key": "bob-key"})
    assert response.status_code == 404
