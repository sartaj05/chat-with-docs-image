"""Notification preferences and optional SMTP delivery."""

from __future__ import annotations

import os
import smtplib
from email.message import EmailMessage
from typing import Any, Dict

from chat_with_docs.workspace_features import read_json, utc_now_iso, write_json


DEFAULT_PREFERENCES = {
    "mentions_enabled": True,
    "job_failures_enabled": True,
    "email_enabled": False,
    "email": "",
}


def load_preferences(path: str, recipient: str) -> Dict[str, Any]:
    records = read_json(path, {})
    if not isinstance(records, dict):
        records = {}
    stored = records.get(str(recipient).casefold(), {})
    if not isinstance(stored, dict):
        stored = {}
    return {**DEFAULT_PREFERENCES, **stored}


def save_preferences(path: str, recipient: str, preferences: Dict[str, Any]) -> Dict[str, Any]:
    records = read_json(path, {})
    if not isinstance(records, dict):
        records = {}
    clean_recipient = str(recipient).strip().lstrip("@").casefold()
    record = {
        "mentions_enabled": bool(preferences.get("mentions_enabled", True)),
        "job_failures_enabled": bool(preferences.get("job_failures_enabled", True)),
        "email_enabled": bool(preferences.get("email_enabled", False)),
        "email": str(preferences.get("email", "")).strip()[:320],
        "updated_at": utc_now_iso(),
    }
    records[clean_recipient] = record
    write_json(path, records)
    return record


def should_notify(path: str, recipient: str, kind: str) -> bool:
    preferences = load_preferences(path, recipient)
    if kind == "mention":
        return preferences["mentions_enabled"]
    if kind == "job_failure":
        return preferences["job_failures_enabled"]
    return True


def smtp_configuration() -> Dict[str, Any]:
    return {
        "host": os.getenv("SMTP_HOST", "").strip(),
        "port": int(os.getenv("SMTP_PORT", "587") or 587),
        "username": os.getenv("SMTP_USERNAME", "").strip(),
        "password": os.getenv("SMTP_PASSWORD", ""),
        "from_address": os.getenv("SMTP_FROM", "").strip(),
        "use_tls": os.getenv("SMTP_USE_TLS", "true").strip().lower() in {"1", "true", "yes"},
    }


def smtp_configured() -> bool:
    config = smtp_configuration()
    return bool(config["host"] and config["from_address"])


def send_notification_email(recipient: str, subject: str, body: str) -> bool:
    config = smtp_configuration()
    if not smtp_configured() or not str(recipient or "").strip():
        return False
    message = EmailMessage()
    message["From"] = config["from_address"]
    message["To"] = str(recipient).strip()
    message["Subject"] = str(subject or "Workspace notification")[:200]
    message.set_content(str(body or "")[:5000])
    with smtplib.SMTP(config["host"], config["port"], timeout=20) as server:
        if config["use_tls"]:
            server.starttls()
        if config["username"]:
            server.login(config["username"], config["password"])
        server.send_message(message)
    return True
