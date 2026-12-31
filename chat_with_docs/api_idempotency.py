"""File-backed idempotency records for API mutation requests."""

from __future__ import annotations

import hashlib
import json
import os
import time
from datetime import datetime, timezone
from typing import Any, Dict, Optional

from chat_with_docs.workspace_features import read_json, write_json


def idempotency_store_path() -> str:
    return os.getenv(
        "API_IDEMPOTENCY_STORE_FILE",
        os.path.join(os.getenv("APP_DATA_DIR", "."), "api_idempotency.json"),
    )


def request_fingerprint(payload: Dict[str, Any]) -> str:
    encoded = json.dumps(payload, sort_keys=True, ensure_ascii=False, default=str).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def get_idempotent_response(
    path: str,
    *,
    key: str,
    workspace_id: str,
    fingerprint: str,
    now: Optional[float] = None,
) -> Optional[Dict[str, Any]]:
    records = read_json(path, [])
    if not isinstance(records, list):
        return None
    current = time.time() if now is None else float(now)
    for record in reversed(records):
        if record.get("key") != str(key) or record.get("workspace_id") != str(workspace_id):
            continue
        if float(record.get("expires_at", 0) or 0) <= current:
            continue
        if record.get("fingerprint") != fingerprint:
            raise ValueError("Idempotency-Key was already used with a different request payload.")
        response = record.get("response")
        return response if isinstance(response, dict) else None
    return None


def save_idempotent_response(
    path: str,
    *,
    key: str,
    workspace_id: str,
    fingerprint: str,
    response: Dict[str, Any],
    ttl_seconds: int = 86400,
) -> None:
    records = read_json(path, [])
    if not isinstance(records, list):
        records = []
    current = time.time()
    records = [
        record for record in records
        if not (
            record.get("key") == str(key)
            and record.get("workspace_id") == str(workspace_id)
        )
    ]
    records.append({
        "key": str(key),
        "workspace_id": str(workspace_id),
        "fingerprint": fingerprint,
        "response": response,
        "created_at": _now_iso(),
        "expires_at": current + max(60, int(ttl_seconds)),
    })
    write_json(path, records[-2000:])
