"""Schedule and delta helpers for OAuth connector synchronization."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional

from chat_with_docs.workspace_features import read_json, utc_now_iso, write_json


def _parse_timestamp(value: str) -> Optional[datetime]:
    if not value:
        return None
    try:
        parsed = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
        return parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)
    except ValueError:
        return None


def load_sync_schedule(path: str) -> List[Dict[str, Any]]:
    records = read_json(path, [])
    return records if isinstance(records, list) else []


def save_sync_schedule(
    path: str,
    *,
    provider: str,
    collection: str,
    interval_minutes: int,
    enabled: bool = True,
    last_sync_at: str = "",
    workspace_id: str = "",
) -> Dict[str, Any]:
    records = load_sync_schedule(path)
    record = {
        "provider": str(provider),
        "collection": str(collection),
        "interval_minutes": max(5, min(int(interval_minutes), 7 * 24 * 60)),
        "enabled": bool(enabled),
        "last_sync_at": str(last_sync_at or ""),
        "workspace_id": str(workspace_id or ""),
        "updated_at": utc_now_iso(),
    }
    records = [
        item for item in records
        if not (item.get("provider") == record["provider"] and item.get("collection") == record["collection"])
    ]
    records.append(record)
    write_json(path, records[-50:])
    return record


def get_sync_schedule(path: str, provider: str, collection: str) -> Optional[Dict[str, Any]]:
    return next(
        (
            item for item in reversed(load_sync_schedule(path))
            if item.get("provider") == provider and item.get("collection") == collection
        ),
        None,
    )


def sync_is_due(schedule: Dict[str, Any], now: Optional[datetime] = None) -> bool:
    if not schedule or not schedule.get("enabled"):
        return False
    last_sync = _parse_timestamp(schedule.get("last_sync_at", ""))
    if last_sync is None:
        return True
    current = now or datetime.now(timezone.utc)
    if current.tzinfo is None:
        current = current.replace(tzinfo=timezone.utc)
    return current >= last_sync + timedelta(minutes=max(5, int(schedule.get("interval_minutes", 60))))


def mark_sync_completed(schedule: Dict[str, Any], now: Optional[datetime] = None) -> Dict[str, Any]:
    updated = dict(schedule)
    updated["last_sync_at"] = utc_now_iso(now)
    updated["updated_at"] = utc_now_iso(now)
    return updated


def filter_manifest_delta(manifest: Dict[str, Any], last_sync_at: str = "") -> Dict[str, Any]:
    if not last_sync_at:
        return {**manifest, "delta": False}
    cursor = _parse_timestamp(last_sync_at)
    if cursor is None:
        return {**manifest, "delta": False}
    accepted = []
    for item in manifest.get("items", []) or []:
        updated = _parse_timestamp(item.get("updated_at", ""))
        if updated is None or updated > cursor:
            accepted.append(item)
    return {**manifest, "items": accepted, "delta": True, "since": last_sync_at}
