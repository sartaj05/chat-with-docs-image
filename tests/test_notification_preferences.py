from chat_with_docs.notification_preferences import (
    load_preferences,
    save_preferences,
    should_notify,
    smtp_configured,
)


def test_notification_preferences_control_notification_kinds(tmp_path):
    path = tmp_path / "notification_preferences.json"
    save_preferences(
        str(path),
        "Alice",
        {
            "mentions_enabled": False,
            "job_failures_enabled": True,
            "email_enabled": True,
            "email": "alice@example.com",
        },
    )

    preferences = load_preferences(str(path), "alice")
    assert preferences["email"] == "alice@example.com"
    assert should_notify(str(path), "alice", "mention") is False
    assert should_notify(str(path), "alice", "job_failure") is True


def test_smtp_configuration_is_not_ready_without_host_or_sender(monkeypatch):
    monkeypatch.delenv("SMTP_HOST", raising=False)
    monkeypatch.delenv("SMTP_FROM", raising=False)

    assert smtp_configured() is False
