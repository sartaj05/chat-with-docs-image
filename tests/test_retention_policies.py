from datetime import datetime, timezone

from chat_with_docs.retention_policies import is_on_legal_hold, retention_expired, set_legal_hold


def test_legal_hold_metadata_is_auditable():
    held = set_legal_hold({"file_name": "contract.pdf"}, True, "alice")
    assert is_on_legal_hold(held) is True
    assert held["legal_hold_updated_by"] == "alice"
    released = set_legal_hold(held, False, "alice")
    assert is_on_legal_hold(released) is False


def test_expired_retention_is_overridden_by_legal_hold():
    now = datetime(2026, 12, 31, tzinfo=timezone.utc)
    assert retention_expired({"retention_until": "2026-12-30T00:00:00Z"}, now) is True
    assert retention_expired({"retention_until": "2026-12-30T00:00:00Z", "legal_hold": True}, now) is False
