"""Health probing and deduplicated uptime notifications."""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from datetime import datetime, timezone
from typing import Any, Callable, Dict, Optional

from chat_with_docs.workspace_features import read_json, write_json


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def probe_health(url: str, timeout: float = 10) -> Dict[str, Any]:
    request = urllib.request.Request(
        str(url),
        headers={"Accept": "text/plain, application/json"},
        method="GET",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            body = response.read(512).decode("utf-8", errors="replace").strip()
            status = int(getattr(response, "status", response.getcode()))
            healthy = 200 <= status < 300 and body.lower() == "ok"
            return {
                "healthy": healthy,
                "status_code": status,
                "body": body[:120],
                "error": "" if healthy else "unexpected health response",
            }
    except urllib.error.HTTPError as error:
        return {"healthy": False, "status_code": error.code, "body": "", "error": str(error)}
    except (OSError, urllib.error.URLError, ValueError) as error:
        return {"healthy": False, "status_code": None, "body": "", "error": str(error)[:300]}


def send_webhook_alert(webhook_url: str, payload: Dict[str, Any], timeout: float = 10) -> bool:
    if not str(webhook_url or "").strip():
        return False
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    request = urllib.request.Request(
        str(webhook_url),
        data=body,
        headers={"Content-Type": "application/json", "Accept": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return 200 <= int(getattr(response, "status", response.getcode())) < 300
    except (OSError, urllib.error.URLError, ValueError):
        return False


def run_uptime_monitor(
    url: str,
    state_path: str,
    *,
    webhook_url: str = "",
    timeout: float = 10,
    alert_cooldown_seconds: int = 900,
    probe: Callable[[str, float], Dict[str, Any]] = probe_health,
    notifier: Callable[[str, Dict[str, Any], float], bool] = send_webhook_alert,
) -> Dict[str, Any]:
    result = probe(url, timeout)
    previous = read_json(state_path, {})
    if not isinstance(previous, dict):
        previous = {}
    now = datetime.now(timezone.utc)
    previous_alert_at = previous.get("last_alert_epoch")
    try:
        previous_alert_at = float(previous_alert_at) if previous_alert_at is not None else None
    except (TypeError, ValueError):
        previous_alert_at = None

    healthy = bool(result.get("healthy"))
    previous_healthy = previous.get("last_healthy")
    recovered = healthy and previous_healthy is False
    outage_started = not healthy and previous_healthy is not False
    cooldown_elapsed = (
        previous_alert_at is None
        or now.timestamp() - previous_alert_at >= max(0, int(alert_cooldown_seconds))
    )
    should_alert = bool(webhook_url) and (recovered or (not healthy and (outage_started or cooldown_elapsed)))
    alert_sent = False
    if should_alert:
        state = "recovered" if healthy else "down"
        payload = {
            "event": "uptime_recovered" if healthy else "uptime_down",
            "state": state,
            "url": str(url),
            "checked_at": _utc_now(),
            "status_code": result.get("status_code"),
            "error": result.get("error", ""),
            "text": (
                f"Chat With Docs health recovered: {url}"
                if healthy else f"Chat With Docs health check failed: {url}"
            ),
        }
        alert_sent = bool(notifier(webhook_url, payload, timeout))
        if alert_sent:
            previous_alert_at = now.timestamp()

    state = {
        "url": str(url),
        "last_healthy": healthy,
        "last_status_code": result.get("status_code"),
        "last_error": result.get("error", ""),
        "last_checked_at": _utc_now(),
        "last_alert_epoch": previous_alert_at,
    }
    write_json(state_path, state)
    return {**result, "alert_sent": alert_sent, "recovered": recovered, "state": state}
