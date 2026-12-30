from scripts.load_test import run_load_test
from scripts.monitoring_alerts import evaluate_alerts
from scripts.queue_validation import run_queue_validation
from scripts.r2_backup_restore_test import run_r2_round_trip
from scripts.rollback_verification import run_rollback_verification
from chat_with_docs.security_controls import SlidingWindowRateLimiter


def test_rate_limiter_blocks_and_expires_events():
    limiter = SlidingWindowRateLimiter(2, 60)

    assert limiter.allow("user", now=100) is True
    assert limiter.allow("user", now=101) is True
    assert limiter.allow("user", now=102) is False
    assert limiter.allow("user", now=161) is True


def test_monitoring_alerts_report_operational_breaches():
    alerts = evaluate_alerts(
        {
            "error_rate_percent": 8,
            "retrieval_p95_ms": 2500,
            "queue_oldest_age_seconds": 500,
            "health_failures": 1,
            "monthly_cost_ratio": 0.9,
        }
    )

    assert {item["name"] for item in alerts} == {
        "error_rate",
        "retrieval_latency",
        "queue_age",
        "health_failures",
        "monthly_cost",
    }


def test_load_and_rollback_checks_fail_cleanly_for_unreachable_urls():
    load = run_load_test("http://127.0.0.1:1", requests=2, workers=2, timeout=0.1)
    rollback = run_rollback_verification("http://127.0.0.1:1", "http://127.0.0.1:2", timeout=0.1)

    assert load["ready"] is False
    assert rollback["ready"] is False


def test_queue_validation_requires_redis(monkeypatch):
    monkeypatch.delenv("REDIS_URL", raising=False)

    report = run_queue_validation(wait_seconds=0.1)

    assert report["ready"] is False
    assert "REDIS_URL" in report["error"]


def test_r2_round_trip_uses_configured_storage(monkeypatch):
    monkeypatch.setenv("R2_ENDPOINT_URL", "https://r2.example")
    monkeypatch.setenv("R2_BUCKET_NAME", "docs")
    monkeypatch.setenv("R2_ACCESS_KEY_ID", "access")
    monkeypatch.setenv("R2_SECRET_ACCESS_KEY", "secret")

    class Body:
        def __init__(self, value):
            self.value = value

        def read(self):
            return self.value

    class FakeR2:
        def __init__(self):
            self.objects = {}

        def put_object(self, **kwargs):
            self.objects[kwargs["Key"]] = kwargs["Body"]

        def get_object(self, **kwargs):
            return {"Body": Body(self.objects[kwargs["Key"]])}

        def delete_object(self, **kwargs):
            self.objects.pop(kwargs["Key"], None)

    from chat_with_docs.durable_storage import DurableStorage

    storage = DurableStorage()
    storage._r2_client = FakeR2()
    report = run_r2_round_trip(storage)

    assert report["ready"] is True
    assert storage._r2_client.objects == {}
