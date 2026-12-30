"""Strict preflight for the PostgreSQL/R2/Redis/Gemini/OIDC staging stack."""

from __future__ import annotations

import json
import os
import sys
from typing import Any, Dict

from chat_with_docs.durable_storage import DurableStorage
from chat_with_docs.healthcheck import run_health_checks


def run_staging_validation() -> Dict[str, Any]:
    storage = DurableStorage()
    report: Dict[str, Any] = {
        "ready": False,
        "checks": {},
    }
    if storage.mode not in {"postgres", "dual-write"}:
        report["checks"]["storage_mode"] = {
            "status": "failed",
            "message": "Set DURABLE_STORAGE_MODE=postgres or dual-write for staging validation.",
        }
        return report

    original_flags = {
        name: os.environ.get(name)
        for name in ("REQUIRE_R2", "REQUIRE_REDIS", "REQUIRE_GEMINI", "REQUIRE_OIDC")
    }
    try:
        for name in original_flags:
            os.environ[name] = "true"
        dependency_report = run_health_checks(storage=storage, require_queue=True)
        report["checks"].update(dependency_report["checks"])
        report["ready"] = dependency_report["ready"] and not dependency_report.get("degraded", False)
    finally:
        for name, value in original_flags.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value
    return report


def main() -> int:
    report = run_staging_validation()
    print(json.dumps(report, indent=2))
    return 0 if report["ready"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
