"""Persistent schedules for workspace summary emails."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional

from chat_with_docs.workspace_features import read_json, utc_now_iso, write_json


def _parse(value: str) -> Optional[datetime]:
    try:
        parsed = datetime.fromisoformat(str(value or "").replace("Z", "+00:00"))
        return parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)
    except ValueError:
        return None


def load_schedules(path: str) -> List[Dict[str, Any]]:
    records = read_json(path, [])
    return records if isinstance(records, list) else []


def save_schedule(
    path: str,
    *,
    workspace_id: str,
    recipient: str,
    collection: str = "",
    interval_hours: int = 24,
    enabled: bool = True,
) -> Dict[str, Any]:
    record = {
        "schedule_id": f"report-{str(workspace_id)}-{str(recipient).casefold()}-{str(collection or '*')}",
        "workspace_id": str(workspace_id),
        "recipient": str(recipient).strip(),
        "collection": str(collection or ""),
        "interval_hours": max(1, min(int(interval_hours), 24 * 31)),
        "enabled": bool(enabled),
        "last_sent_at": "",
        "updated_at": utc_now_iso(),
    }
    records = [item for item in load_schedules(path) if item.get("schedule_id") != record["schedule_id"]]
    records.append(record)
    write_json(path, records[-500:])
    return record


def due_schedules(path: str, now: Optional[datetime] = None) -> List[Dict[str, Any]]:
    current = now or datetime.now(timezone.utc)
    result = []
    for item in load_schedules(path):
        if not item.get("enabled"):
            continue
        last = _parse(item.get("last_sent_at", ""))
        if last is None or current >= last + timedelta(hours=max(1, int(item.get("interval_hours", 24)))):
            result.append(dict(item))
    return result


def mark_sent(path: str, schedule_id: str, now: Optional[datetime] = None) -> bool:
    records = load_schedules(path)
    for record in records:
        if record.get("schedule_id") == schedule_id:
            record["last_sent_at"] = (now or datetime.now(timezone.utc)).isoformat(timespec="seconds")
            record["updated_at"] = record["last_sent_at"]
            write_json(path, records)
            return True
    return False


def build_report(workspace_id: str, collection: str, files: List[Dict[str, Any]]) -> str:
    title = f"Workspace report — {workspace_id}"
    scope = collection or "all collections"
    names = [str(item.get("file_name", "Unknown")) for item in files]
    lines = [title, f"Scope: {scope}", f"Indexed files: {len(names)}"]
    if names:
        lines.append("Files: " + ", ".join(names[:20]))
    return "\n".join(lines)
