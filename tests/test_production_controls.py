import pytest

from chat_with_docs.healthcheck import production_configuration_gaps, run_health_checks
from chat_with_docs.production_controls import QuotaConfig, QuotaExceeded, quota_violations, raise_for_quota


def test_quota_config_reads_limits_and_allows_zero(monkeypatch):
    monkeypatch.setenv("QUOTA_STORAGE_MB", "2")
    monkeypatch.setenv("QUOTA_DOCUMENT_CHUNKS", "0")
    monkeypatch.setenv("QUOTA_PAGES", "4")
    monkeypatch.setenv("QUOTA_ACTIVE_JOBS", "1")
    monkeypatch.setenv("QUOTA_GEMINI_USD_MONTH", "3.5")

    config = QuotaConfig.from_env()

    assert config.storage_bytes == 2 * 1024 * 1024
    assert config.document_chunks == 0
    assert config.pages == 4
    assert config.active_jobs == 1
    assert config.gemini_cost_usd_month == 3.5


def test_quota_validation_reports_projected_usage():
    config = QuotaConfig(storage_bytes=100, document_chunks=2, pages=0, active_jobs=1, gemini_cost_usd_month=5)
    usage = {"storage_bytes": 90, "document_chunks": 1, "active_jobs": 1, "gemini_cost_usd_month": 4}

    violations = quota_violations(
        usage,
        config,
        {"storage_bytes": 20, "document_chunks": 2, "gemini_cost_usd_month": 2},
    )

    assert any("storage quota exceeded" in item for item in violations)
    assert any("document chunks quota exceeded" in item for item in violations)
    assert any("monthly Gemini cost quota exceeded" in item for item in violations)
    assert not any("pages quota exceeded" in item for item in violations)
    with pytest.raises(QuotaExceeded):
        raise_for_quota(usage, config, {"active_jobs": 1})


def test_local_health_check_skips_production_dependencies(monkeypatch):
    monkeypatch.setenv("DURABLE_STORAGE_MODE", "local")
    monkeypatch.delenv("REQUIRE_GEMINI", raising=False)
    monkeypatch.delenv("REQUIRE_R2", raising=False)
    monkeypatch.delenv("REQUIRE_REDIS", raising=False)
    monkeypatch.delenv("REQUIRE_OIDC", raising=False)

    report = run_health_checks()

    assert report["ready"] is True
    assert report["checks"]["postgres"]["status"] == "skipped"
    assert report["checks"]["r2"]["status"] == "skipped"
    assert report["checks"]["redis"]["status"] == "skipped"
    assert report["checks"]["oidc"]["status"] == "skipped"


def test_missing_production_services_can_use_degraded_startup(monkeypatch):
    monkeypatch.setenv("DURABLE_STORAGE_MODE", "postgres")
    monkeypatch.setenv("ALLOW_DEGRADED_STARTUP", "true")
    monkeypatch.setenv("REQUIRE_R2", "true")
    monkeypatch.setenv("REQUIRE_REDIS", "true")
    monkeypatch.setenv("REQUIRE_GEMINI", "true")
    monkeypatch.setenv("REQUIRE_OIDC", "true")
    for name in (
        "DATABASE_URL",
        "R2_ENDPOINT_URL",
        "R2_BUCKET_NAME",
        "R2_ACCESS_KEY_ID",
        "R2_SECRET_ACCESS_KEY",
        "REDIS_URL",
        "GOOGLE_API_KEY",
    ):
        monkeypatch.delenv(name, raising=False)

    report = run_health_checks()

    assert report["ready"] is True
    assert report["degraded"] is True
    assert set(report["checks"]) == {"oidc", "postgres", "r2", "redis", "gemini"}
    assert len(production_configuration_gaps()) == 5


def test_required_oidc_health_check_fails_without_secrets(monkeypatch, tmp_path):
    monkeypatch.setenv("DURABLE_STORAGE_MODE", "local")
    monkeypatch.setenv("ALLOW_DEGRADED_STARTUP", "false")
    monkeypatch.setenv("REQUIRE_OIDC", "true")
    monkeypatch.setenv("STREAMLIT_AUTH_SECRETS_FILE", str(tmp_path / "missing.toml"))

    report = run_health_checks()

    assert report["ready"] is False
    assert report["checks"]["oidc"]["status"] == "failed"
    assert "secrets.toml" in report["checks"]["oidc"]["message"]


def test_required_oidc_health_check_accepts_complete_secrets(monkeypatch, tmp_path):
    secrets_path = tmp_path / "secrets.toml"
    secrets_path.write_text(
        """GOOGLE_API_KEY = \"test-key\"\n\n[auth]\nredirect_uri = \"https://example.com/oauth2callback\"\ncookie_secret = \"test-cookie-secret\"\nclient_id = \"test-client-id\"\nclient_secret = \"test-client-secret\"\nserver_metadata_url = \"https://accounts.google.com/.well-known/openid-configuration\"\n""",
        encoding="utf-8",
    )
    monkeypatch.setenv("DURABLE_STORAGE_MODE", "local")
    monkeypatch.setenv("REQUIRE_OIDC", "true")
    monkeypatch.setenv("STREAMLIT_AUTH_SECRETS_FILE", str(secrets_path))

    report = run_health_checks()

    assert report["ready"] is True
    assert report["checks"]["oidc"]["status"] == "ok"
