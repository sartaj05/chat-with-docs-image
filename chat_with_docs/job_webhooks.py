"""Signed job lifecycle webhooks for external integrations."""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import time
import urllib.error
import urllib.request
import uuid
from datetime import datetime, timezone
from typing import Any, Callable, Dict


def webhook_configured() -> bool:
    return bool(os.getenv("JOB_WEBHOOK_URL", "").strip() and os.getenv("JOB_WEBHOOK_SECRET", "").strip())


def sign_payload(secret: str, body: bytes) -> str:
    digest = hmac.new(str(secret).encode("utf-8"), body, hashlib.sha256).hexdigest()
    return f"sha256={digest}"


def verify_signature(secret: str, body: bytes, signature: str) -> bool:
    return hmac.compare_digest(sign_payload(secret, body), str(signature or ""))


def _send(url: str, body: bytes, signature: str, timeout: float) -> bool:
    request = urllib.request.Request(
        url,
        data=body,
        headers={
            "Content-Type": "application/json",
            "X-Chat-With-Docs-Signature": signature,
            "X-Chat-With-Docs-Event": "job.lifecycle",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return 200 <= int(getattr(response, "status", response.getcode())) < 300
    except (OSError, urllib.error.URLError, ValueError):
        return False


def emit_job_webhook(
    event: str,
    payload: Dict[str, Any],
    *,
    sender: Callable[[str, bytes, str, float], bool] = _send,
    sleep: Callable[[float], None] = time.sleep,
) -> Dict[str, Any]:
    """Deliver a bounded, signed event; never raises into the worker."""

    url = os.getenv("JOB_WEBHOOK_URL", "").strip()
    secret = os.getenv("JOB_WEBHOOK_SECRET", "")
    if not url or not secret:
        return {"configured": False, "delivered": False, "attempts": 0}
    envelope = {
        "event_id": str(uuid.uuid4()),
        "event": str(event),
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "data": payload,
    }
    body = json.dumps(envelope, ensure_ascii=False, sort_keys=True).encode("utf-8")
    signature = sign_payload(secret, body)
    try:
        max_retries = max(1, min(int(os.getenv("JOB_WEBHOOK_MAX_RETRIES", "3")), 5))
    except ValueError:
        max_retries = 3
    attempts = 0
    for attempt in range(max_retries):
        attempts += 1
        if sender(url, body, signature, 10.0):
            return {"configured": True, "delivered": True, "attempts": attempts, "event_id": envelope["event_id"]}
        if attempt + 1 < max_retries:
            sleep(min(2 ** attempt, 8))
    return {"configured": True, "delivered": False, "attempts": attempts, "event_id": envelope["event_id"]}
