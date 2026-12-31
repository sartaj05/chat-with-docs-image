"""Verify connector events and wake the delta-sync scheduler."""

from __future__ import annotations

import hashlib
import hmac
import json
from typing import Any, Dict

from chat_with_docs.workspace_features import read_json, utc_now_iso, write_json


def verify_event_signature(raw_body: bytes, signature: str, secret: str) -> bool:
    expected = hmac.new(str(secret).encode(), raw_body, hashlib.sha256).hexdigest()
    supplied = str(signature or "").removeprefix("sha256=")
    return bool(secret) and hmac.compare_digest(expected, supplied)


def handle_connector_event(path: str, payload: Dict[str, Any]) -> Dict[str, Any]:
    provider = str(payload.get("provider", "")).strip()
    collection = str(payload.get("collection", "")).strip()
    workspace_id = str(payload.get("workspace_id", "")).strip()
    if not provider or not collection:
        raise ValueError("connector events require provider and collection")
    records = read_json(path, [])
    if not isinstance(records, list):
        records = []
    matched = 0
    for record in records:
        if record.get("provider") != provider or record.get("collection") != collection:
            continue
        if workspace_id and record.get("workspace_id") != workspace_id:
            continue
        record["last_sync_at"] = ""
        record["last_event_at"] = utc_now_iso()
        record["last_event_type"] = str(payload.get("event_type", "changed"))[:100]
        matched += 1
    write_json(path, records)
    return {"provider": provider, "collection": collection, "matched_schedules": matched, "status": "queued"}


def parse_event(raw_body: bytes) -> Dict[str, Any]:
    value = json.loads(raw_body.decode("utf-8"))
    if not isinstance(value, dict):
        raise ValueError("connector event must be a JSON object")
    return value
