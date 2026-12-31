"""Small, dependency-free helpers for expiring authentication actions."""

from __future__ import annotations

import hashlib
import os
import re
import secrets
import time


EMAIL_PATTERN = re.compile(r"^[^\s@]+@[^\s@]+\.[^\s@]+$")


def generate_auth_token() -> str:
    return secrets.token_urlsafe(32)


def token_digest(token: str) -> str:
    return hashlib.sha256(str(token or "").encode("utf-8")).hexdigest()


def token_expiry(env_name: str, default_seconds: int) -> float:
    try:
        ttl = max(60, int(os.getenv(env_name, str(default_seconds))))
    except ValueError:
        ttl = default_seconds
    return time.time() + ttl


def valid_email(email: str) -> bool:
    return bool(EMAIL_PATTERN.fullmatch(str(email or "").strip()))
