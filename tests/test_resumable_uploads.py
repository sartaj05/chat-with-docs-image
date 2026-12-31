import hashlib

import pytest

from chat_with_docs.resumable_uploads import (
    assemble_session,
    create_session,
    delete_session,
    save_chunk,
)


def test_resumable_upload_round_trip_and_checksum(tmp_path, monkeypatch):
    monkeypatch.setenv("RESUMABLE_UPLOAD_DIR", str(tmp_path))
    data = b"a" * (64 * 1024) + b"b" * (64 * 1024)
    session = create_session(
        workspace_id="alice",
        collection="research",
        file_name="notes.txt",
        total_size=len(data),
        chunk_size=64 * 1024,
        checksum_sha256=hashlib.sha256(data).hexdigest(),
    )
    save_chunk(session["session_id"], "alice", 1, data[64 * 1024:])
    result = save_chunk(session["session_id"], "alice", 0, data[:64 * 1024])
    assert result["complete"] is True
    metadata, assembled = assemble_session(session["session_id"], "alice")
    assert assembled == data
    assert metadata["sha256"] == hashlib.sha256(data).hexdigest()


def test_resumable_upload_rejects_wrong_workspace_and_missing_chunks(tmp_path, monkeypatch):
    monkeypatch.setenv("RESUMABLE_UPLOAD_DIR", str(tmp_path))
    session = create_session(
        workspace_id="alice", collection="research", file_name="notes.txt", total_size=4, chunk_size=64 * 1024
    )
    with pytest.raises(ValueError, match="not found"):
        save_chunk(session["session_id"], "bob", 0, b"data")
    with pytest.raises(ValueError, match="All chunks"):
        assemble_session(session["session_id"], "alice")
    assert delete_session(session["session_id"], "alice") is True
