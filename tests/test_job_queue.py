import pytest

from job_queue import get_job_status, queue_enabled, retry_document_processing


def test_queue_is_disabled_without_redis(monkeypatch):
    monkeypatch.delenv("REDIS_URL", raising=False)

    assert queue_enabled() is False
    assert get_job_status("missing-job")["status"] == "unavailable"


def test_retry_requires_redis(monkeypatch):
    monkeypatch.delenv("REDIS_URL", raising=False)

    with pytest.raises(RuntimeError, match="REDIS_URL"):
        retry_document_processing("missing-job")
