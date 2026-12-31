import app


def test_email_verification_and_password_reset_lifecycle(monkeypatch, tmp_path):
    monkeypatch.setattr(app, "AUTH_DB", str(tmp_path / "auth.db"))
    monkeypatch.setattr(app, "USERS_FILE", str(tmp_path / "users.json"))
    monkeypatch.setattr(app, "generate_auth_token", lambda: "fixed-auth-token")
    monkeypatch.setattr(app, "smtp_configured", lambda: False)

    created, message = app.register_user("alice", "old-password", "alice@example.com")
    assert created
    assert "SMTP" in message
    assert app.load_users()["alice"]["email_verified"] is False

    verified, message = app.verify_email_token("fixed-auth-token")
    assert verified
    assert "verified" in message.lower()
    assert app.load_users()["alice"]["email_verified"] is True

    generic = app.request_password_reset("alice@example.com")
    assert "If an account matches" in generic
    reset, message = app.reset_password_with_token(
        "fixed-auth-token", "new-password", "new-password"
    )
    assert reset
    assert app.verify_password("new-password", app.load_users()["alice"]["password_hash"])


def test_username_only_accounts_remain_verified_and_reset_is_generic(monkeypatch, tmp_path):
    monkeypatch.setattr(app, "AUTH_DB", str(tmp_path / "auth.db"))
    monkeypatch.setattr(app, "USERS_FILE", str(tmp_path / "users.json"))

    created, _ = app.register_user("localuser", "password")
    assert created
    assert app.load_users()["localuser"]["email_verified"] is True
    assert "If an account matches" in app.request_password_reset("unknown-user")
