"""Production dependency readiness checks for the web service and worker."""

from __future__ import annotations

import json
import os
import time
import tomllib
from pathlib import Path
from typing import Any, Dict, Optional

from chat_with_docs.durable_storage import DurableStorage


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


def allow_degraded_startup(storage: Optional[DurableStorage] = None) -> bool:
    """Return whether the web app may run with local/basic fallbacks."""
    storage = storage or DurableStorage()
    return _flag("ALLOW_DEGRADED_STARTUP", default=storage.mode == "local")


def production_configuration_gaps(storage: Optional[DurableStorage] = None) -> list[str]:
    """Describe missing optional production integrations without connecting to them."""
    storage = storage or DurableStorage()
    gaps: list[str] = []
    if not storage.database_url:
        gaps.append("PostgreSQL + pgvector (DATABASE_URL)")
    if not storage.r2_enabled:
        gaps.append("Cloudflare R2 (R2_* settings)")
    if not os.getenv("REDIS_URL", "").strip():
        gaps.append("Redis queue (REDIS_URL)")
    if not os.getenv("GOOGLE_API_KEY", "").strip():
        gaps.append("Gemini API key (GOOGLE_API_KEY)")
    if _load_oidc_auth_config().get("error"):
        gaps.append("OIDC authentication (Streamlit secrets.toml)")
    return gaps


def _oidc_secrets_candidates() -> list[Path]:
    """Return likely Streamlit secrets locations without exposing their contents."""
    candidates: list[Path] = []
    explicit_path = os.getenv("STREAMLIT_AUTH_SECRETS_FILE", "").strip()
    if explicit_path:
        candidates.append(Path(explicit_path))
    candidates.extend(
        [
            Path("/etc/secrets/secrets.toml"),
            Path(__file__).resolve().parents[1] / ".streamlit" / "secrets.toml",
            Path.cwd() / ".streamlit" / "secrets.toml",
            Path.home() / ".streamlit" / "secrets.toml",
        ]
    )

    unique: list[Path] = []
    seen: set[str] = set()
    for candidate in candidates:
        normalized = str(candidate.expanduser())
        if normalized not in seen:
            seen.add(normalized)
            unique.append(Path(normalized))
    return unique


def _load_oidc_auth_config() -> Dict[str, Any]:
    required_keys = {
        "redirect_uri",
        "cookie_secret",
        "client_id",
        "client_secret",
        "server_metadata_url",
    }
    placeholder_values = {
        "",
        "xxx",
        "replace-with-a-long-random-secret",
        "your-oidc-client-id",
        "your-oidc-client-secret",
    }
    parse_errors: list[str] = []

    for path in _oidc_secrets_candidates():
        if not path.is_file():
            continue
        try:
            with path.open("rb") as secrets_file:
                document = tomllib.load(secrets_file)
        except (OSError, tomllib.TOMLDecodeError) as error:
            parse_errors.append(f"{path.name}: {type(error).__name__}")
            continue

        auth = document.get("auth")
        if not isinstance(auth, dict):
            return {"error": "[auth] section is missing."}
        missing = sorted(key for key in required_keys if not str(auth.get(key, "")).strip())
        if missing:
            return {"error": "[auth] is missing required settings: " + ", ".join(missing)}
        placeholders = sorted(
            key for key in required_keys if str(auth.get(key, "")).strip() in placeholder_values
        )
        if placeholders:
            return {"error": "[auth] contains placeholder settings: " + ", ".join(placeholders)}
        return {"path": str(path)}

    if parse_errors:
        return {"error": "Could not parse Streamlit auth secrets (" + ", ".join(parse_errors) + ")."}
    return {"error": "No Streamlit secrets.toml file was found."}


def _check_oidc_auth() -> str:
    result = _load_oidc_auth_config()
    if result.get("error"):
        raise RuntimeError(result["error"])
    return "OIDC auth configuration is present"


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
    require_oidc = _flag("REQUIRE_OIDC", False)
    checks: Dict[str, Any] = {}

    if require_oidc:
        checks["oidc"] = _check(True, _check_oidc_auth)
    else:
        checks["oidc"] = _skipped("OIDC auth is not required for this configuration")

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
    degraded = bool(required_failures) and allow_degraded_startup(storage) and require_queue is None
    return {
        "ready": not required_failures or degraded,
        "degraded": degraded,
        "checks": checks,
    }


def main() -> int:
    from dotenv import load_dotenv
    load_dotenv()
    report = run_health_checks()
    print(json.dumps(report, indent=2))
    return 0 if report["ready"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
