import pytest

from chat_with_docs.job_queue import cancel_document_processing, get_job_status, queue_enabled, retry_document_processing
from chat_with_docs.healthcheck import run_health_checks


def test_queue_is_disabled_without_redis(monkeypatch):
    monkeypatch.delenv("REDIS_URL", raising=False)

    assert queue_enabled() is False
    assert get_job_status("missing-job")["status"] == "unavailable"


def test_retry_requires_redis(monkeypatch):
    monkeypatch.delenv("REDIS_URL", raising=False)

    with pytest.raises(RuntimeError, match="REDIS_URL"):
        retry_document_processing("missing-job")


def test_cancel_requires_redis(monkeypatch):
    monkeypatch.delenv("REDIS_URL", raising=False)

    with pytest.raises(RuntimeError, match="REDIS_URL"):
        cancel_document_processing("missing-job")


def test_worker_readiness_stays_strict_without_queue(monkeypatch):
    monkeypatch.setenv("DURABLE_STORAGE_MODE", "postgres")
    monkeypatch.setenv("ALLOW_DEGRADED_STARTUP", "true")
    monkeypatch.delenv("DATABASE_URL", raising=False)
    monkeypatch.delenv("REDIS_URL", raising=False)

    report = run_health_checks(require_queue=True)

    assert report["ready"] is False
    assert report["degraded"] is False
