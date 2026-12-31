from chat_with_docs.enterprise_sso import enterprise_sso_status


def test_sso_status_reports_missing_oidc_configuration(monkeypatch):
    monkeypatch.setenv("ENTERPRISE_SSO_ENABLED", "true")
    monkeypatch.setenv("ENTERPRISE_SSO_PROVIDER", "oidc")
    monkeypatch.delenv("OIDC_CLIENT_ID", raising=False)
    status = enterprise_sso_status()
    assert status["configured"] is False
    assert "OIDC_CLIENT_ID" in status["missing"]


def test_sso_status_does_not_expose_secret_values(monkeypatch):
    monkeypatch.setenv("ENTERPRISE_SSO_ENABLED", "true")
    monkeypatch.setenv("ENTERPRISE_SSO_PROVIDER", "saml")
    monkeypatch.setenv("ENTERPRISE_SSO_ENTITY_ID", "entity")
    monkeypatch.setenv("ENTERPRISE_SSO_METADATA_URL", "https://idp.example/meta")
    monkeypatch.setenv("ENTERPRISE_SSO_CERTIFICATE", "private-certificate")
    status = enterprise_sso_status()
    assert status["configured"] is True
    assert "private-certificate" not in str(status)
