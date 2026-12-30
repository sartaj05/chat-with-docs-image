"""Small persistent notification inbox used by local and basic mode."""

from __future__ import annotations

import secrets
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from chat_with_docs.workspace_features import read_json, utc_now_iso, write_json


def _recipient(value: str) -> str:
    return str(value or "").strip().lstrip("@").casefold()


def add_notification(
    path: str | Path,
    *,
    recipient: str,
    kind: str,
    title: str,
    body: str = "",
    workspace_id: str = "",
    dedupe_key: str = "",
    now: Optional[str] = None,
) -> Dict[str, Any]:
    recipient = _recipient(recipient)
    if not recipient:
        raise ValueError("Notification recipient is required.")
    notifications = read_json(path, [])
    if not isinstance(notifications, list):
        notifications = []
    if dedupe_key:
        for item in notifications:
            if (
                item.get("recipient") == recipient
                and item.get("workspace_id") == str(workspace_id)
                and item.get("dedupe_key") == dedupe_key
            ):
                return item
    record = {
        "notification_id": f"notification-{secrets.token_hex(8)}",
        "recipient": recipient,
        "workspace_id": str(workspace_id),
        "kind": str(kind or "general"),
        "title": str(title or "Notification")[:200],
        "body": str(body or "")[:2000],
        "dedupe_key": str(dedupe_key or ""),
        "created_at": now or utc_now_iso(),
        "read_at": None,
    }
    notifications.append(record)
    write_json(path, notifications[-1000:])
    return record


def list_notifications(
    path: str | Path,
    *,
    recipient: str,
    workspace_id: str = "",
    include_read: bool = False,
    limit: int = 50,
) -> List[Dict[str, Any]]:
    recipient = _recipient(recipient)
    notifications = read_json(path, [])
    if not isinstance(notifications, list):
        return []
    result = []
    for item in reversed(notifications):
        if item.get("recipient") != recipient:
            continue
        if workspace_id and item.get("workspace_id") != str(workspace_id):
            continue
        if not include_read and item.get("read_at"):
            continue
        result.append(item)
        if len(result) >= max(1, min(int(limit), 200)):
            break
    return result


def mark_notification_read(path: str | Path, notification_id: str) -> bool:
    notifications = read_json(path, [])
    if not isinstance(notifications, list):
        return False
    changed = False
    for item in notifications:
        if item.get("notification_id") == notification_id and not item.get("read_at"):
            item["read_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
            changed = True
    if changed:
        write_json(path, notifications)
    return changed


def mark_all_notifications_read(path: str | Path, recipient: str, workspace_id: str = "") -> int:
    recipient = _recipient(recipient)
    notifications = read_json(path, [])
    if not isinstance(notifications, list):
        return 0
    updated = 0
    timestamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
    for item in notifications:
        if (
            item.get("recipient") == recipient
            and (not workspace_id or item.get("workspace_id") == str(workspace_id))
            and not item.get("read_at")
        ):
            item["read_at"] = timestamp
            updated += 1
    if updated:
        write_json(path, notifications)
    return updated


def unread_count(path: str | Path, recipient: str, workspace_id: str = "") -> int:
    return len(list_notifications(path, recipient=recipient, workspace_id=workspace_id, include_read=False, limit=200))
