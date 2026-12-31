"""Encrypted persistence for OAuth connector tokens."""

from __future__ import annotations

import json
import os
import time
from datetime import datetime, timezone
from typing import Any, Dict, Optional

from cryptography.fernet import Fernet, InvalidToken

from chat_with_docs.workspace_features import read_json, write_json


def _now_epoch() -> float:
    return time.time()


def _utc_iso(timestamp: Optional[float] = None) -> str:
    value = datetime.fromtimestamp(timestamp or _now_epoch(), timezone.utc)
    return value.isoformat(timespec="seconds")


def _fernet() -> Optional[Fernet]:
    raw_key = os.getenv("CONNECTOR_TOKEN_ENCRYPTION_KEY", "").strip()
    if not raw_key:
        return None
    try:
        return Fernet(raw_key.encode("ascii"))
    except (ValueError, UnicodeEncodeError):
        return None


def token_vault_available() -> bool:
    return _fernet() is not None


def _record_key(provider: str, workspace_id: str, collection: str) -> str:
    return "|".join((str(provider), str(workspace_id), str(collection)))


def _encrypted_records(path: str) -> list[Dict[str, Any]]:
    records = read_json(path, [])
    return records if isinstance(records, list) else []


def save_connector_token(
    path: str,
    *,
    provider: str,
    workspace_id: str,
    collection: str,
    token: Dict[str, Any],
    now: Optional[float] = None,
) -> bool:
    """Encrypt and persist a provider token, returning False if no key exists."""

    cipher = _fernet()
    if cipher is None or not token.get("access_token"):
        return False
    timestamp = now if now is not None else _now_epoch()
    expires_in = int(token.get("expires_in") or 0)
    expires_at = timestamp + expires_in if expires_in > 0 else 0
    payload = {
        "provider": str(provider),
        "workspace_id": str(workspace_id),
        "collection": str(collection),
        "token": dict(token),
        "saved_at": _utc_iso(timestamp),
        "expires_at": expires_at,
    }
    encrypted = cipher.encrypt(
        json.dumps(payload, ensure_ascii=False).encode("utf-8")
    ).decode("ascii")
    record = {
        "key": _record_key(provider, workspace_id, collection),
        "provider": str(provider),
        "workspace_id": str(workspace_id),
        "collection": str(collection),
        "saved_at": payload["saved_at"],
        "expires_at": expires_at,
        "payload": encrypted,
    }
    records = [
        item for item in _encrypted_records(path)
        if item.get("key") != record["key"]
    ]
    records.append(record)
    write_json(path, records[-100:])
    return True


def load_connector_token(
    path: str,
    *,
    provider: str,
    workspace_id: str,
    collection: str,
) -> Optional[Dict[str, Any]]:
    """Decrypt a token record for a background job."""

    cipher = _fernet()
    if cipher is None:
        return None
    wanted = _record_key(provider, workspace_id, collection)
    records = _encrypted_records(path)
    matching = [
        record for record in records
        if record.get("key") == wanted
    ] or [
        record for record in records
        if record.get("provider") == str(provider)
        and record.get("workspace_id") in {"", str(workspace_id)}
    ]
    for record in reversed(matching):
        try:
            payload = json.loads(
                cipher.decrypt(record["payload"].encode("ascii")).decode("utf-8")
            )
        except (InvalidToken, KeyError, TypeError, UnicodeDecodeError, json.JSONDecodeError):
            return None
        token = payload.get("token")
        return token if isinstance(token, dict) and token.get("access_token") else None
    return None


def connector_token_expiry(
    path: str,
    *,
    provider: str,
    workspace_id: str,
    collection: str,
) -> Optional[float]:
    """Return the stored expiry timestamp without decrypting token contents."""

    wanted = _record_key(provider, workspace_id, collection)
    records = _encrypted_records(path)
    matching = [
        record for record in records
        if record.get("key") == wanted
    ] or [
        record for record in records
        if record.get("provider") == str(provider)
        and record.get("workspace_id") in {"", str(workspace_id)}
    ]
    for record in reversed(matching):
        try:
            return float(record.get("expires_at") or 0) or None
        except (TypeError, ValueError):
            return None
    return None
