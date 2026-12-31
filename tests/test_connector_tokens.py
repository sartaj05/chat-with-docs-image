import json

from cryptography.fernet import Fernet

from chat_with_docs.connector_tokens import (
    connector_token_expiry,
    load_connector_token,
    save_connector_token,
)


def test_connector_tokens_are_encrypted_and_round_trip(tmp_path, monkeypatch):
    monkeypatch.setenv("CONNECTOR_TOKEN_ENCRYPTION_KEY", Fernet.generate_key().decode())
    path = tmp_path / "connector_tokens.json"
    token = {"access_token": "secret-access", "refresh_token": "secret-refresh", "expires_in": 3600}

    assert save_connector_token(
        str(path),
        provider="google_drive",
        workspace_id="alice",
        collection="drive",
        token=token,
        now=1000,
    )
    raw = json.loads(path.read_text(encoding="utf-8"))
    assert raw[0]["payload"]
    assert "secret-access" not in path.read_text(encoding="utf-8")
    assert connector_token_expiry(
        str(path), provider="google_drive", workspace_id="alice", collection="drive"
    ) == 4600
    assert load_connector_token(
        str(path), provider="google_drive", workspace_id="alice", collection="drive"
    ) == token
    assert load_connector_token(
        str(path),
        provider="google_drive",
        workspace_id="local-folder",
        collection="custom-collection",
    ) == token
