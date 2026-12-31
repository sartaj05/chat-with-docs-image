"""File-backed resumable upload sessions for the API service."""

from __future__ import annotations

import hashlib
import math
import os
import secrets
import shutil
from pathlib import Path
from typing import Any, Dict, Optional

from chat_with_docs.workspace_features import read_json, write_json


DEFAULT_CHUNK_SIZE = 5 * 1024 * 1024
MAX_CHUNK_SIZE = 20 * 1024 * 1024


def upload_session_root() -> Path:
    root = Path(os.getenv("RESUMABLE_UPLOAD_DIR", os.path.join(os.getenv("APP_DATA_DIR", "."), "upload_sessions")))
    root.mkdir(parents=True, exist_ok=True)
    return root


def _session_path(session_id: str) -> Path:
    return upload_session_root() / str(session_id)


def _meta_path(session_id: str) -> Path:
    return _session_path(session_id) / "metadata.json"


def create_session(
    *,
    workspace_id: str,
    collection: str,
    file_name: str,
    total_size: int,
    content_type: str = "",
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    checksum_sha256: str = "",
) -> Dict[str, Any]:
    total_size = int(total_size)
    if total_size <= 0:
        raise ValueError("total_size must be positive")
    chunk_size = max(64 * 1024, min(int(chunk_size or DEFAULT_CHUNK_SIZE), MAX_CHUNK_SIZE))
    session_id = "upload_" + secrets.token_urlsafe(18)
    directory = _session_path(session_id)
    directory.mkdir(parents=True, exist_ok=False)
    metadata = {
        "session_id": session_id,
        "workspace_id": str(workspace_id),
        "collection": str(collection),
        "file_name": str(file_name),
        "content_type": str(content_type or "application/octet-stream"),
        "total_size": total_size,
        "chunk_size": chunk_size,
        "total_chunks": math.ceil(total_size / chunk_size),
        "checksum_sha256": str(checksum_sha256 or "").lower(),
        "received_chunks": [],
        "status": "active",
    }
    write_json(_meta_path(session_id), metadata)
    return metadata


def load_session(session_id: str, workspace_id: str) -> Optional[Dict[str, Any]]:
    metadata = read_json(_meta_path(session_id), {})
    if not isinstance(metadata, dict) or metadata.get("workspace_id") != str(workspace_id):
        return None
    return metadata


def save_chunk(session_id: str, workspace_id: str, chunk_index: int, data: bytes) -> Dict[str, Any]:
    metadata = load_session(session_id, workspace_id)
    if not metadata or metadata.get("status") != "active":
        raise ValueError("Upload session not found or no longer active")
    chunk_index = int(chunk_index)
    if not 0 <= chunk_index < int(metadata["total_chunks"]):
        raise ValueError("Chunk index is outside the upload session")
    expected_size = int(metadata["chunk_size"])
    if chunk_index == int(metadata["total_chunks"]) - 1:
        expected_size = int(metadata["total_size"]) - expected_size * (int(metadata["total_chunks"]) - 1)
    if len(data) != expected_size:
        raise ValueError(f"Chunk size mismatch; expected {expected_size} bytes")
    chunk_path = _session_path(session_id) / f"chunk-{chunk_index:08d}.part"
    chunk_path.write_bytes(data)
    received = set(int(item) for item in metadata.get("received_chunks", []))
    received.add(chunk_index)
    metadata["received_chunks"] = sorted(received)
    write_json(_meta_path(session_id), metadata)
    return {
        "session_id": session_id,
        "chunk_index": chunk_index,
        "received_chunks": len(received),
        "total_chunks": metadata["total_chunks"],
        "complete": len(received) == int(metadata["total_chunks"]),
    }


def assemble_session(session_id: str, workspace_id: str) -> tuple[Dict[str, Any], bytes]:
    metadata = load_session(session_id, workspace_id)
    if not metadata or metadata.get("status") != "active":
        raise ValueError("Upload session not found or no longer active")
    if len(metadata.get("received_chunks", [])) != int(metadata["total_chunks"]):
        raise ValueError("All chunks must be uploaded before completion")
    parts = []
    for index in range(int(metadata["total_chunks"])):
        path = _session_path(session_id) / f"chunk-{index:08d}.part"
        if not path.is_file():
            raise ValueError(f"Chunk {index} is missing")
        parts.append(path.read_bytes())
    data = b"".join(parts)
    if len(data) != int(metadata["total_size"]):
        raise ValueError("Assembled upload size does not match the session")
    digest = hashlib.sha256(data).hexdigest()
    expected_digest = str(metadata.get("checksum_sha256", "") or "").lower()
    if expected_digest and not secrets.compare_digest(digest, expected_digest):
        raise ValueError("Upload checksum does not match")
    metadata["status"] = "completed"
    metadata["sha256"] = digest
    write_json(_meta_path(session_id), metadata)
    return metadata, data


def delete_session(session_id: str, workspace_id: str) -> bool:
    metadata = load_session(session_id, workspace_id)
    if not metadata:
        return False
    shutil.rmtree(_session_path(session_id), ignore_errors=True)
    return True
