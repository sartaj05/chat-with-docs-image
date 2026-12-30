"""Optional Sentry, structured logging, latency, and AI usage instrumentation."""

from __future__ import annotations

import json
import logging
import os
import sys
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Any, Dict, Iterator, Optional

try:
    import sentry_sdk
except ImportError:
    sentry_sdk = None


LOGGER_NAME = "chat_with_docs"
_logger = logging.getLogger(LOGGER_NAME)
_context: Dict[str, Any] = {}
_sentry_initialized = False
_observability_initialized = False


def _float_env(name: str, default: float) -> float:
    try:
        return max(0.0, min(1.0, float(os.getenv(name, str(default)))))
    except (TypeError, ValueError):
        return default


def _safe_value(value: Any) -> Any:
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def _safe_fields(fields: Dict[str, Any]) -> Dict[str, Any]:
    blocked = ("api_key", "secret", "password", "prompt", "context", "question", "answer")
    clean = {}
    for key, value in fields.items():
        if any(part in str(key).lower() for part in blocked):
            clean[key] = "[REDACTED]"
        else:
            clean[key] = _safe_value(value)
    return clean


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "level": record.levelname,
            "service": getattr(record, "service", os.getenv("SERVICE_NAME", "chat-with-docs")),
            "logger": record.name,
            "event": record.getMessage(),
        }
        payload.update(_safe_fields(_context))
        payload.update(_safe_fields(getattr(record, "structured_fields", {})))
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        return json.dumps(payload, ensure_ascii=False, default=str)


def configure_logging(service: str = "web") -> logging.Logger:
    _logger.setLevel(os.getenv("LOG_LEVEL", "INFO").upper())
    _logger.propagate = False
    if not _logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(JsonFormatter())
        _logger.addHandler(handler)
    _context["service"] = service
    return _logger


def initialize_observability(service: str = "web") -> logging.Logger:
    global _observability_initialized, _sentry_initialized
    if _observability_initialized and _context.get("service"):
        service = str(_context["service"])
    logger = configure_logging(service)
    _observability_initialized = True
    dsn = os.getenv("SENTRY_DSN", "").strip()
    if dsn and sentry_sdk is not None and not _sentry_initialized:
        sentry_sdk.init(
            dsn=dsn,
            environment=os.getenv("SENTRY_ENVIRONMENT", "production"),
            release=os.getenv("APP_RELEASE", ""),
            traces_sample_rate=_float_env("SENTRY_TRACES_SAMPLE_RATE", 0.1),
            send_default_pii=False,
        )
        sentry_sdk.set_tag("service", service)
        _sentry_initialized = True
        logger.info("sentry_initialized", extra={"structured_fields": {"environment": os.getenv("SENTRY_ENVIRONMENT", "production")}})
    return logger


def set_observability_context(**fields: Any) -> None:
    _context.update(_safe_fields(fields))
    if sentry_sdk is not None and _sentry_initialized:
        for key, value in _safe_fields(fields).items():
            try:
                sentry_sdk.set_tag(key, str(value))
            except Exception:
                continue


def get_observability_context() -> Dict[str, Any]:
    return dict(_context)


def log_event(event: str, level: int = logging.INFO, **fields: Any) -> None:
    configure_logging(_context.get("service", "web"))
    _logger.log(level, event, extra={"structured_fields": fields})


def capture_exception(error: BaseException, **fields: Any) -> None:
    log_event(
        "exception",
        level=logging.ERROR,
        error_type=type(error).__name__,
        error_message=str(error)[:500],
        **fields,
    )
    if sentry_sdk is not None and _sentry_initialized:
        try:
            sentry_sdk.capture_exception(error)
        except Exception:
            return


def record_metric(name: str, value: float, unit: str = "none", **fields: Any) -> None:
    log_event(
        "metric",
        metric_name=name,
        metric_value=round(float(value), 4),
        metric_unit=unit,
        **fields,
    )
    if sentry_sdk is not None and _sentry_initialized:
        try:
            set_measurement = getattr(sentry_sdk, "set_measurement", None)
            if set_measurement is not None:
                set_measurement(name, float(value), unit=unit)
        except Exception:
            return


def extract_usage_metadata(response: Any) -> Dict[str, int]:
    usage = getattr(response, "usage_metadata", None)
    if usage is None:
        usage = getattr(response, "usageMetadata", None)
    if usage is None:
        return {}
    values = {}
    aliases = {
        "input_tokens": ("prompt_token_count", "promptTokenCount"),
        "output_tokens": ("candidates_token_count", "candidatesTokenCount"),
        "total_tokens": ("total_token_count", "totalTokenCount"),
    }
    for key, names in aliases.items():
        for name in names:
            value = usage.get(name) if isinstance(usage, dict) else getattr(usage, name, None)
            if value is not None:
                try:
                    values[key] = int(value)
                except (TypeError, ValueError):
                    pass
                break
    if "total_tokens" not in values:
        values["total_tokens"] = values.get("input_tokens", 0) + values.get("output_tokens", 0)
    return values


def _estimated_cost(provider: str, usage: Dict[str, int]) -> float:
    if provider != "Gemini":
        return 0.0
    try:
        input_rate = float(os.getenv("GEMINI_INPUT_USD_PER_1M", "0"))
        output_rate = float(os.getenv("GEMINI_OUTPUT_USD_PER_1M", "0"))
    except (TypeError, ValueError):
        return 0.0
    return (
        usage.get("input_tokens", 0) * input_rate
        + usage.get("output_tokens", 0) * output_rate
    ) / 1_000_000


def record_model_usage(
    provider: str,
    model: str,
    operation: str,
    usage: Optional[Dict[str, int]],
    latency_ms: float,
    status: str = "ok",
) -> Dict[str, Any]:
    normalized_usage = usage or {}
    record = {
        "provider": provider,
        "model": model,
        "operation": operation,
        "input_tokens": int(normalized_usage.get("input_tokens", 0)),
        "output_tokens": int(normalized_usage.get("output_tokens", 0)),
        "total_tokens": int(normalized_usage.get("total_tokens", 0)),
        "estimated_cost_usd": round(_estimated_cost(provider, normalized_usage), 8),
        "latency_ms": round(float(latency_ms), 2),
        "status": status,
    }
    log_event("model_usage", **record)
    record_metric(f"ai.{operation}.latency_ms", latency_ms, "millisecond", provider=provider, model=model)
    record_metric(f"ai.{operation}.total_tokens", record["total_tokens"], "none", provider=provider, model=model)
    if record["estimated_cost_usd"]:
        record_metric(f"ai.{operation}.estimated_cost_usd", record["estimated_cost_usd"], "none", provider=provider, model=model)
    return record


@contextmanager
def observe_operation(operation: str, **fields: Any) -> Iterator[None]:
    started = time.perf_counter()
    log_event("operation_started", operation=operation, **fields)
    try:
        yield
    except Exception as error:
        capture_exception(error, operation=operation, **fields)
        raise
    finally:
        latency_ms = (time.perf_counter() - started) * 1000
        record_metric(f"{operation}.latency_ms", latency_ms, "millisecond", **fields)
        log_event("operation_finished", operation=operation, latency_ms=round(latency_ms, 2), **fields)
