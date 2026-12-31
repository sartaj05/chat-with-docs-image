from pathlib import Path


def test_api_reference_documents_real_integration_surface():
    document = Path("API.md").read_text(encoding="utf-8")
    for section in (
        "/_stcore/health",
        "run_connector_scheduler",
        "share_links",
        "uptime_monitor",
        "public REST CRUD API",
        "CONNECTOR_TOKEN_ENCRYPTION_KEY",
    ):
        assert section in document
