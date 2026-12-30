"""Production quota configuration and validation helpers."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any, Dict, List


class QuotaExceeded(RuntimeError):
    """Raised when a workspace would exceed a configured production quota."""


def _non_negative_int(name: str, default: int) -> int:
    try:
        return max(0, int(os.getenv(name, str(default))))
    except (TypeError, ValueError):
        return default


def _non_negative_float(name: str, default: float) -> float:
    try:
        return max(0.0, float(os.getenv(name, str(default))))
    except (TypeError, ValueError):
        return default


@dataclass(frozen=True)
class QuotaConfig:
    """Workspace limits. A zero value disables that individual limit."""

    storage_bytes: int = 1024 * 1024 * 1024
    document_chunks: int = 100_000
    pages: int = 10_000
    active_jobs: int = 10
    gemini_cost_usd_month: float = 25.0

    @classmethod
    def from_env(cls) -> "QuotaConfig":
        return cls(
            storage_bytes=_non_negative_int("QUOTA_STORAGE_MB", 1024) * 1024 * 1024,
            document_chunks=_non_negative_int("QUOTA_DOCUMENT_CHUNKS", 100_000),
            pages=_non_negative_int("QUOTA_PAGES", 10_000),
            active_jobs=_non_negative_int("QUOTA_ACTIVE_JOBS", 10),
            gemini_cost_usd_month=_non_negative_float("QUOTA_GEMINI_USD_MONTH", 25.0),
        )

    def as_dict(self) -> Dict[str, Any]:
        return {
            "storage_bytes": self.storage_bytes,
            "document_chunks": self.document_chunks,
            "pages": self.pages,
            "active_jobs": self.active_jobs,
            "gemini_cost_usd_month": self.gemini_cost_usd_month,
        }


def quota_violations(
    usage: Dict[str, Any],
    config: QuotaConfig,
    additions: Dict[str, Any] | None = None,
) -> List[str]:
    """Return human-readable violations for the projected workspace usage."""
    additions = additions or {}
    projected = {
        key: float(usage.get(key, 0) or 0) + float(additions.get(key, 0) or 0)
        for key in (
            "storage_bytes",
            "document_chunks",
            "pages",
            "active_jobs",
            "gemini_cost_usd_month",
        )
    }
    limits = config.as_dict()
    labels = {
        "storage_bytes": "storage",
        "document_chunks": "document chunks",
        "pages": "pages",
        "active_jobs": "active jobs",
        "gemini_cost_usd_month": "monthly Gemini cost",
    }
    violations = []
    for key, limit in limits.items():
        if limit and projected[key] > float(limit):
            if key == "storage_bytes":
                current_mb = projected[key] / (1024 * 1024)
                limit_mb = float(limit) / (1024 * 1024)
                violations.append(f"storage quota exceeded ({current_mb:.1f} MB of {limit_mb:.1f} MB)")
            elif key == "gemini_cost_usd_month":
                violations.append(
                    f"monthly Gemini cost quota exceeded (${projected[key]:.2f} of ${float(limit):.2f})"
                )
            else:
                violations.append(
                    f"{labels[key]} quota exceeded ({int(projected[key])} of {int(limit)})"
                )
    return violations


def raise_for_quota(
    usage: Dict[str, Any],
    config: QuotaConfig,
    additions: Dict[str, Any] | None = None,
) -> None:
    violations = quota_violations(usage, config, additions)
    if violations:
        raise QuotaExceeded("Workspace quota exceeded: " + "; ".join(violations))


def format_quota_usage(usage: Dict[str, Any], config: QuotaConfig) -> str:
    storage_mb = float(usage.get("storage_bytes", 0) or 0) / (1024 * 1024)
    limit_mb = config.storage_bytes / (1024 * 1024) if config.storage_bytes else 0
    storage_label = f"{storage_mb:.1f} MB"
    if limit_mb:
        storage_label += f" / {limit_mb:.0f} MB"
    chunks_label = str(int(usage.get("document_chunks", 0) or 0))
    if config.document_chunks:
        chunks_label += f" / {config.document_chunks} chunks"
    jobs_label = str(int(usage.get("active_jobs", 0) or 0))
    if config.active_jobs:
        jobs_label += f" / {config.active_jobs} jobs"
    return f"Storage {storage_label} · {chunks_label} · Active jobs {jobs_label}"
