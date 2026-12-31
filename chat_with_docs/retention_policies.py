"""Retention and legal-hold decisions shared by UI, API, and cleanup jobs."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Dict


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def is_on_legal_hold(metadata: Dict[str, Any]) -> bool:
    return bool((metadata or {}).get("legal_hold"))


def set_legal_hold(metadata: Dict[str, Any], enabled: bool, actor: str = "system") -> Dict[str, Any]:
    updated = dict(metadata or {})
    updated["legal_hold"] = bool(enabled)
    updated["legal_hold_updated_at"] = utc_now().isoformat(timespec="seconds")
    updated["legal_hold_updated_by"] = str(actor or "system")[:200]
    return updated


def retention_expired(metadata: Dict[str, Any], now: datetime | None = None) -> bool:
    value = str((metadata or {}).get("retention_until", "") or "").strip()
    if not value or is_on_legal_hold(metadata):
        return False
    try:
        deadline = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return False
    if deadline.tzinfo is None:
        deadline = deadline.replace(tzinfo=timezone.utc)
    return deadline <= (now or utc_now())
