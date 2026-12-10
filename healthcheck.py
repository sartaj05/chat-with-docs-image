"""Production dependency readiness checks for the web service and worker."""

from __future__ import annotations

import json
import os
import time
from typing import Any, Dict, Optional

from durable_storage import DurableStorage


def _flag(name: str, default: bool = False) -> bool:
    return os.getenv(name, "1" if default else "0").strip().lower() not in {"0", "false", "no", "off"}


def _missing(message: str):
    raise RuntimeError(message)


def _check(required: bool, callback) -> Dict[str, Any]:
    started = time.perf_counter()
    try:
        message = callback()
        return {
            "status": "ok",
            "required": required,
            "latency_ms": round((time.perf_counter() - started) * 1000, 2),
            "message": message or "ready",
        }
    except Exception as error:
        return {
            "status": "failed",
            "required": required,
            "latency_ms": round((time.perf_counter() - started) * 1000, 2),
            "message": str(error)[:500],
        }


def _skipped(message: str) -> Dict[str, Any]:
    return {"status": "skipped", "required": False, "latency_ms": 0.0, "message": message}


def run_health_checks(
    storage: Optional[DurableStorage] = None,
    require_queue: Optional[bool] = None,
) -> Dict[str, Any]:
    """Check configured production dependencies without exposing credentials."""
    storage = storage or DurableStorage()
    require_postgres = storage.mode in {"postgres", "dual-write"}
    require_r2 = require_postgres and _flag("REQUIRE_R2", True)
    require_redis = (
        require_queue
        if require_queue is not None
        else require_postgres and _flag("REQUIRE_REDIS", True)
    )
    require_gemini = _flag("REQUIRE_GEMINI", False)
    checks: Dict[str, Any] = {}

    if require_postgres:
        if not storage.database_url:
            checks["postgres"] = _check(True, lambda: _missing("DATABASE_URL is not configured."))
        else:
            def postgres_probe():
                with storage._connect() as connection:
                    with connection.cursor() as cursor:
                        cursor.execute("SELECT 1")
                        cursor.fetchone()
                        cursor.execute("SELECT 1 FROM pg_extension WHERE extname = 'vector'")
                        if cursor.fetchone() is None:
                            raise RuntimeError("pgvector extension is not installed.")
                return "PostgreSQL and pgvector are ready"

            checks["postgres"] = _check(True, postgres_probe)
    else:
        checks["postgres"] = _skipped("local storage mode")

    if require_r2:
        def r2_probe():
            storage._get_r2_client().head_bucket(Bucket=storage.r2_bucket_name)
            return "Cloudflare R2 is ready"

        checks["r2"] = _check(True, r2_probe)
    else:
        checks["r2"] = _skipped("R2 is not required for this configuration")

    if require_redis:
        def redis_probe():
            if not os.getenv("REDIS_URL", "").strip():
                raise RuntimeError("REDIS_URL is not configured.")
            from redis import Redis
            if not Redis.from_url(os.environ["REDIS_URL"], decode_responses=False).ping():
                raise RuntimeError("Redis ping failed.")
            return "Redis queue is ready"

        checks["redis"] = _check(True, redis_probe)
    else:
        checks["redis"] = _skipped("Redis queue is not required for this configuration")

    if require_gemini:
        def gemini_probe():
            if not os.getenv("GOOGLE_API_KEY", "").strip():
                raise RuntimeError("GOOGLE_API_KEY is not configured.")
            return "GOOGLE_API_KEY is configured"

        checks["gemini"] = _check(True, gemini_probe)
    else:
        checks["gemini"] = _skipped("Gemini key check is disabled")

    required_failures = [name for name, result in checks.items() if result["required"] and result["status"] != "ok"]
    return {"ready": not required_failures, "checks": checks}


def main() -> int:
    from dotenv import load_dotenv
    load_dotenv()
    report = run_health_checks()
    print(json.dumps(report, indent=2))
    return 0 if report["ready"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
