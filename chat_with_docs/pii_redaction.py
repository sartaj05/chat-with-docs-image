"""Detect and optionally redact common high-risk identifiers."""

from __future__ import annotations

import re
from typing import Dict


PATTERNS = {
    "email": re.compile(r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b", re.IGNORECASE),
    "phone": re.compile(r"(?<!\d)(?:\+?\d[\d\s().-]{8,}\d)(?!\d)"),
    "ssn": re.compile(r"(?<!\d)\d{3}-\d{2}-\d{4}(?!\d)"),
    "card": re.compile(r"(?<!\d)(?:\d[ -]*?){13,19}(?!\d)"),
}


def scan_pii(text: str) -> Dict[str, int]:
    value = str(text or "")
    return {kind: len(pattern.findall(value)) for kind, pattern in PATTERNS.items() if pattern.search(value)}


def redact_text(text: str) -> tuple[str, Dict[str, int]]:
    value = str(text or "")
    counts = scan_pii(value)
    for kind, pattern in PATTERNS.items():
        value = pattern.sub(f"[REDACTED_{kind.upper()}]", value)
    return value, counts
