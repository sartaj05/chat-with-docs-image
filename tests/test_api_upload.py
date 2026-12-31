import json

from fastapi.testclient import TestClient

import api


def _configure_api_key(monkeypatch, workspace_id="alice"):
    monkeypatch.setenv(
        "API_KEYS_JSON",
        json.dumps({"test-key": {"username": workspace_id, "workspace_id": workspace_id, "role": "editor"}}),
    )


def test_api_upload_validates_and_queues_files(monkeypatch):
    _configure_api_key(monkeypatch)
    monkeypatch.setattr(api.streamlit_app, "queue_storage_ready", lambda: True)
    monkeypatch.setattr(api.streamlit_app, "find_duplicate_uploaded_files", lambda _collection, _files: {})
    monkeypatch.setattr(api.streamlit_app, "persist_uploaded_source", lambda upload, _collection: f"sources/{upload.name}")
    monkeypatch.setattr(api.streamlit_app.durable_storage, "enforce_upload_quota", lambda *args, **kwargs: {})
    monkeypatch.setattr(api.streamlit_app.durable_storage, "save_processing_job", lambda *args, **kwargs: None)
    monkeypatch.setattr(api.streamlit_app, "audit_event", lambda *args, **kwargs: None)
    queued = {}

    def fake_enqueue(payload):
        queued["payload"] = payload
        return "job-123"

    monkeypatch.setattr(api.streamlit_app, "enqueue_document_processing", fake_enqueue)
    response = TestClient(api.app).post(
        "/api/v1/collections/research/documents/upload",
        headers={"X-API-Key": "test-key"},
        files=[("files", ("notes.txt", b"important notes", "text/plain"))],
    )

    assert response.status_code == 202
    body = response.json()
    assert body["status"] == "queued"
    assert body["job_id"] == "job-123"
    assert body["accepted_files"] == ["notes.txt"]
    assert queued["payload"]["workspace_id"] == "alice"
    assert queued["payload"]["collection_name"] == "research"
    assert queued["payload"]["files"][0]["object_key"] == "sources/notes.txt"


def test_api_upload_rejects_unsupported_files_before_staging(monkeypatch):
    _configure_api_key(monkeypatch)
    monkeypatch.setattr(api.streamlit_app, "queue_storage_ready", lambda: True)
    staged = []
    monkeypatch.setattr(api.streamlit_app, "persist_uploaded_source", lambda *args: staged.append(args))

    response = TestClient(api.app).post(
        "/api/v1/collections/research/documents/upload",
        headers={"X-API-Key": "test-key"},
        files=[("files", ("malware.exe", b"not supported", "application/octet-stream"))],
    )

    assert response.status_code == 400
    assert "unsupported file type" in response.json()["detail"][0].lower()
    assert staged == []


def test_api_upload_skips_duplicate_content_without_creating_a_job(monkeypatch):
    _configure_api_key(monkeypatch)
    monkeypatch.setattr(api.streamlit_app, "queue_storage_ready", lambda: True)
    monkeypatch.setattr(
        api.streamlit_app,
        "find_duplicate_uploaded_files",
        lambda _collection, _files: {"notes.txt": "existing-notes.txt"},
    )
    enqueue_called = []
    monkeypatch.setattr(api.streamlit_app, "enqueue_document_processing", lambda payload: enqueue_called.append(payload))

    response = TestClient(api.app).post(
        "/api/v1/collections/research/documents/upload",
        headers={"X-API-Key": "test-key"},
        files=[("files", ("notes.txt", b"same content", "text/plain"))],
    )

    assert response.status_code == 202
    assert response.json()["status"] == "skipped"
    assert response.json()["duplicate_files"] == {"notes.txt": "existing-notes.txt"}
    assert enqueue_called == []


def test_job_status_is_workspace_scoped(monkeypatch):
    monkeypatch.setenv(
        "API_KEYS_JSON",
        json.dumps({
            "alice-key": {"username": "alice", "workspace_id": "alice", "role": "viewer"},
            "bob-key": {"username": "bob", "workspace_id": "bob", "role": "viewer"},
        }),
    )
    monkeypatch.setattr(
        api.streamlit_app,
        "get_job_status",
        lambda _job_id: {
            "id": "job-123",
            "status": "processing",
            "meta": {"workspace_id": "alice", "collection_name": "research", "progress": 40, "message": "OCR"},
            "result": None,
            "error": None,
        },
    )
    client = TestClient(api.app)
    owned = client.get("/api/v1/jobs/job-123", headers={"X-API-Key": "alice-key"})
    foreign = client.get("/api/v1/jobs/job-123", headers={"X-API-Key": "bob-key"})

    assert owned.status_code == 200
    assert owned.json()["progress"] == 40
    assert foreign.status_code == 404


def test_resumable_api_upload_completes_into_the_background_queue(monkeypatch, tmp_path):
    _configure_api_key(monkeypatch)
    monkeypatch.setenv("RESUMABLE_UPLOAD_DIR", str(tmp_path))
    monkeypatch.setattr(api.streamlit_app, "queue_storage_ready", lambda: True)
    monkeypatch.setattr(api.streamlit_app, "find_duplicate_uploaded_files", lambda _collection, _files: {})
    monkeypatch.setattr(api.streamlit_app, "persist_uploaded_source", lambda upload, _collection: f"sources/{upload.name}")
    monkeypatch.setattr(api.streamlit_app.durable_storage, "enforce_upload_quota", lambda *args, **kwargs: {})
    monkeypatch.setattr(api.streamlit_app.durable_storage, "save_processing_job", lambda *args, **kwargs: None)
    monkeypatch.setattr(api.streamlit_app, "audit_event", lambda *args, **kwargs: None)
    monkeypatch.setattr(api.streamlit_app, "enqueue_document_processing", lambda payload: "resumable-job")
    client = TestClient(api.app)
    headers = {"X-API-Key": "test-key"}

    started = client.post(
        "/api/v1/collections/research/uploads/resumable",
        headers=headers,
        json={"file_name": "notes.txt", "total_size": 4, "content_type": "text/plain"},
    )
    assert started.status_code == 201
    session_id = started.json()["session_id"]

    chunk = client.put(
        f"/api/v1/uploads/resumable/{session_id}/chunks/0",
        headers={**headers, "Content-Type": "application/octet-stream"},
        content=b"data",
    )
    assert chunk.status_code == 200
    assert chunk.json()["complete"] is True

    completed = client.post(
        f"/api/v1/uploads/resumable/{session_id}/complete",
        headers=headers,
        json={"ai_provider": "Gemini Cloud"},
    )
    assert completed.status_code == 202
    assert completed.json()["job_id"] == "resumable-job"


def test_api_upload_idempotency_replays_without_a_second_job(monkeypatch, tmp_path):
    _configure_api_key(monkeypatch)
    monkeypatch.setenv("API_IDEMPOTENCY_STORE_FILE", str(tmp_path / "idempotency.json"))
    monkeypatch.setattr(api.streamlit_app, "queue_storage_ready", lambda: True)
    monkeypatch.setattr(api.streamlit_app, "find_duplicate_uploaded_files", lambda _collection, _files: {})
    monkeypatch.setattr(api.streamlit_app, "persist_uploaded_source", lambda upload, _collection: f"sources/{upload.name}")
    monkeypatch.setattr(api.streamlit_app.durable_storage, "enforce_upload_quota", lambda *args, **kwargs: {})
    monkeypatch.setattr(api.streamlit_app.durable_storage, "save_processing_job", lambda *args, **kwargs: None)
    monkeypatch.setattr(api.streamlit_app, "audit_event", lambda *args, **kwargs: None)
    jobs = []
    monkeypatch.setattr(api.streamlit_app, "enqueue_document_processing", lambda payload: jobs.append(payload) or "idempotent-job")
    client = TestClient(api.app)
    headers = {"X-API-Key": "test-key", "Idempotency-Key": "upload-1"}

    first = client.post(
        "/api/v1/collections/research/documents/upload",
        headers=headers,
        files=[("files", ("notes.txt", b"same", "text/plain"))],
    )
    second = client.post(
        "/api/v1/collections/research/documents/upload",
        headers=headers,
        files=[("files", ("notes.txt", b"same", "text/plain"))],
    )
    changed = client.post(
        "/api/v1/collections/research/documents/upload",
        headers=headers,
        files=[("files", ("notes.txt", b"different", "text/plain"))],
    )

    assert first.status_code == 202
    assert second.status_code == 202
    assert first.json()["job_id"] == second.json()["job_id"]
    assert len(jobs) == 1
    assert changed.status_code == 409
