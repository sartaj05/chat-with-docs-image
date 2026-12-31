"""Hashed API-key lifecycle storage for trusted integrations."""

from __future__ import annotations

import hashlib
import hmac
import os
import secrets
import time
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

from chat_with_docs.workspace_features import read_json, write_json


ROLE_SCOPES = {
    "viewer": ("documents:read", "jobs:read"),
    "editor": ("documents:read", "documents:write", "jobs:read", "jobs:control", "ai:use"),
    "admin": ("documents:read", "documents:write", "jobs:read", "jobs:control", "ai:use", "admin:keys"),
    "owner": ("documents:read", "documents:write", "jobs:read", "jobs:control", "ai:use", "admin:keys"),
}


def scopes_for_role(role: str, scopes: Optional[List[str]] = None) -> Tuple[str, ...]:
    allowed = tuple(str(item).strip() for item in (scopes or ()) if str(item).strip())
    return tuple(dict.fromkeys(allowed or ROLE_SCOPES.get(str(role).lower(), ROLE_SCOPES["viewer"])))


def api_key_store_path() -> str:
    return os.getenv("API_KEY_STORE_FILE", os.path.join(os.getenv("APP_DATA_DIR", "."), "api_keys.json"))


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def key_digest(raw_key: str) -> str:
    return hashlib.sha256(str(raw_key or "").encode("utf-8")).hexdigest()


def generate_raw_key() -> str:
    return "cdx_" + secrets.token_urlsafe(32)


def _load(path: str) -> List[Dict[str, Any]]:
    records = read_json(path, [])
    return records if isinstance(records, list) else []


def _save(path: str, records: List[Dict[str, Any]]) -> None:
    write_json(path, records[-1000:])


def create_api_key(
    path: str,
    *,
    username: str,
    workspace_id: str,
    role: str = "viewer",
    scopes: Optional[List[str]] = None,
    expires_at: Optional[float] = None,
    raw_key: Optional[str] = None,
) -> Tuple[str, Dict[str, Any]]:
    clean_role = str(role or "viewer").lower()
    if clean_role not in {"viewer", "editor", "admin", "owner"}:
        raise ValueError("role must be viewer, editor, admin, or owner")
    secret = raw_key or generate_raw_key()
    record = {
        "key_id": "key_" + secrets.token_hex(8),
        "key_digest": key_digest(secret),
        "username": str(username).strip().lower(),
        "workspace_id": str(workspace_id).strip(),
        "role": clean_role,
        "scopes": list(scopes_for_role(clean_role, scopes)),
        "created_at": utc_now_iso(),
        "expires_at": expires_at,
        "revoked_at": None,
        "last_used_at": None,
    }
    if not record["username"] or not record["workspace_id"]:
        raise ValueError("username and workspace_id are required")
    records = _load(path)
    records.append(record)
    _save(path, records)
    return secret, {key: value for key, value in record.items() if key != "key_digest"}


def list_api_keys(path: str, *, include_revoked: bool = False) -> List[Dict[str, Any]]:
    records = load_api_key_records(path, include_revoked=include_revoked)
    return [
        {key: value for key, value in record.items() if key != "key_digest"}
        for record in reversed(records)
    ]


def load_api_key_records(path: str, *, include_revoked: bool = False) -> List[Dict[str, Any]]:
    records = _load(path)
    if not include_revoked:
        records = [record for record in records if not record.get("revoked_at")]
    return records


def resolve_api_key(path: str, raw_key: str, *, now: Optional[float] = None) -> Optional[Dict[str, Any]]:
    digest = key_digest(raw_key)
    current = time.time() if now is None else float(now)
    for record in reversed(_load(path)):
        if not hmac.compare_digest(str(record.get("key_digest", "")), digest):
            continue
        if record.get("revoked_at"):
            return None
        expires_at = record.get("expires_at")
        if expires_at is not None and float(expires_at) <= current:
            return None
        return dict(record)
    return None


def touch_api_key(path: str, raw_key: str) -> bool:
    digest = key_digest(raw_key)
    records = _load(path)
    for record in records:
        if hmac.compare_digest(str(record.get("key_digest", "")), digest):
            record["last_used_at"] = utc_now_iso()
            _save(path, records)
            return True
    return False


def revoke_api_key(path: str, key_id: str) -> bool:
    records = _load(path)
    for record in records:
        if record.get("key_id") == key_id and not record.get("revoked_at"):
            record["revoked_at"] = utc_now_iso()
            _save(path, records)
            return True
    return False
