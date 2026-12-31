from chat_with_docs.pii_redaction import redact_text, scan_pii


def test_pii_scan_reports_types_without_returning_raw_values():
    counts = scan_pii("Contact jane@example.com or 555-123-4567.")
    assert counts["email"] == 1
    assert counts["phone"] == 1


def test_redaction_replaces_sensitive_values():
    redacted, counts = redact_text("Email jane@example.com, SSN 123-45-6789")
    assert counts["email"] == 1
    assert counts["ssn"] == 1
    assert "jane@example.com" not in redacted
    assert "123-45-6789" not in redacted
    assert "[REDACTED_EMAIL]" in redacted
