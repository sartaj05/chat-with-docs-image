"""Secure, expiring links for sharing one indexed document."""

from __future__ import annotations

import hashlib
import hmac
import json
import secrets
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional
from urllib.parse import urlencode


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def utc_now_iso(now: Optional[datetime] = None) -> str:
    value = now or utc_now()
    if value.tzinfo is None:
        value = value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc).isoformat(timespec="seconds")


def _parse_timestamp(value: str) -> datetime:
    parsed = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)


def _read_records(path: str | Path) -> List[Dict[str, Any]]:
    try:
        with open(path, "r", encoding="utf-8") as file:
            records = json.load(file)
    except (OSError, json.JSONDecodeError):
        return []
    return records if isinstance(records, list) else []


def _write_records(path: str | Path, records: List[Dict[str, Any]]) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(target.suffix + ".tmp")
    with open(temporary, "w", encoding="utf-8") as file:
        json.dump(records[-500:], file, ensure_ascii=False, indent=2)
    temporary.replace(target)


def _token_digest(token: str) -> str:
    return hashlib.sha256(str(token).encode("utf-8")).hexdigest()


def create_share_link(
    path: str | Path,
    *,
    workspace_id: str,
    collection_name: str,
    file_name: str,
    documents_path: str | Path,
    expires_in_minutes: int = 60,
    base_url: str = "",
    now: Optional[datetime] = None,
) -> Dict[str, Any]:
    minutes = max(5, min(int(expires_in_minutes), 7 * 24 * 60))
    created_at = now or utc_now()
    token = secrets.token_urlsafe(32)
    record = {
        "share_id": f"share-{secrets.token_hex(10)}",
        "token_hash": _token_digest(token),
        "workspace_id": str(workspace_id),
        "collection_name": str(collection_name),
        "file_name": str(file_name),
        "documents_path": str(Path(documents_path).resolve()),
        "created_at": utc_now_iso(created_at),
        "expires_at": utc_now_iso(created_at + timedelta(minutes=minutes)),
        "revoked": False,
    }
    records = _read_records(path)
    records.append(record)
    _write_records(path, records)
    clean_base_url = str(base_url or "").strip().rstrip("/")
    query = urlencode({"share": token})
    link = f"{clean_base_url}?{query}" if clean_base_url else f"?{query}"
    return {**record, "url": link, "token": token}


def resolve_share_token(
    path: str | Path,
    token: str,
    *,
    now: Optional[datetime] = None,
) -> Optional[Dict[str, Any]]:
    if not str(token or "").strip():
        return None
    current = now or utc_now()
    token_hash = _token_digest(token)
    for record in reversed(_read_records(path)):
        if not hmac.compare_digest(str(record.get("token_hash", "")), token_hash):
            continue
        if record.get("revoked"):
            return None
        try:
            if _parse_timestamp(record.get("expires_at", "")) <= current.astimezone(timezone.utc):
                return None
        except (TypeError, ValueError):
            return None
        return record
    return None


def revoke_share_link(path: str | Path, share_id: str) -> bool:
    records = _read_records(path)
    changed = False
    for record in records:
        if record.get("share_id") == share_id and not record.get("revoked"):
            record["revoked"] = True
            record["revoked_at"] = utc_now_iso()
            changed = True
    if changed:
        _write_records(path, records)
    return changed


def list_share_links(
    path: str | Path,
    *,
    workspace_id: str = "",
    collection_name: str = "",
    file_name: str = "",
    include_expired: bool = False,
    now: Optional[datetime] = None,
) -> List[Dict[str, Any]]:
    current = now or utc_now()
    result = []
    for record in reversed(_read_records(path)):
        if workspace_id and record.get("workspace_id") != workspace_id:
            continue
        if collection_name and record.get("collection_name") != collection_name:
            continue
        if file_name and record.get("file_name") != file_name:
            continue
        try:
            expired = _parse_timestamp(record.get("expires_at", "")) <= current.astimezone(timezone.utc)
        except (TypeError, ValueError):
            expired = True
        if not include_expired and (expired or record.get("revoked")):
            continue
        result.append({**record, "expired": expired})
    return result


def load_shared_document_text(record: Dict[str, Any]) -> str:
    """Read only the file named by a server-created share record."""
    path = Path(str(record.get("documents_path", ""))).resolve()
    if not path.is_file():
        return ""
    try:
        with open(path, "r", encoding="utf-8") as file:
            raw_documents = json.load(file)
    except (OSError, json.JSONDecodeError):
        return ""
    if not isinstance(raw_documents, list):
        return ""
    file_name = str(record.get("file_name", ""))
    return "\n\n".join(
        str(item.get("page_content", ""))
        for item in raw_documents
        if isinstance(item, dict)
        and isinstance(item.get("metadata"), dict)
        and item["metadata"].get("file_name") == file_name
    ).strip()
