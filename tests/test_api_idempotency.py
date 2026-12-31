import pytest

from chat_with_docs.api_idempotency import (
    get_idempotent_response,
    request_fingerprint,
    save_idempotent_response,
)


def test_idempotency_replays_same_payload_and_rejects_changed_payload(tmp_path):
    path = tmp_path / "idempotency.json"
    fingerprint = request_fingerprint({"file": "notes.txt", "sha256": "abc"})
    save_idempotent_response(
        str(path),
        key="request-1",
        workspace_id="alice",
        fingerprint=fingerprint,
        response={"job_id": "job-1", "status": "queued"},
        ttl_seconds=3600,
    )
    assert get_idempotent_response(
        str(path), key="request-1", workspace_id="alice", fingerprint=fingerprint
    )["job_id"] == "job-1"
    with pytest.raises(ValueError, match="different request"):
        get_idempotent_response(
            str(path),
            key="request-1",
            workspace_id="alice",
            fingerprint=request_fingerprint({"file": "other.txt"}),
        )
