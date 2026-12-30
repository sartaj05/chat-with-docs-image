import json

from chat_with_docs import connectors


class FakeResponse:
    def __init__(self, payload):
        self.payload = json.dumps(payload).encode("utf-8")

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def read(self):
        return self.payload


def test_pkce_authorization_url_contains_state_and_challenge(monkeypatch):
    monkeypatch.setenv("GOOGLE_DRIVE_CLIENT_ID", "drive-client")
    monkeypatch.setenv("CONNECTOR_OAUTH_REDIRECT_URI", "http://localhost:8501")
    pkce = connectors.create_pkce_state()

    url = connectors.build_authorization_url(
        "google_drive",
        "http://localhost:8501",
        pkce["state"],
        pkce["code_challenge"],
    )

    assert "client_id=drive-client" in url
    assert f"state={pkce['state']}" in url
    assert "code_challenge_method=S256" in url


def test_exchange_oauth_code_uses_pkce_and_never_requires_a_secret(monkeypatch):
    monkeypatch.setenv("DROPBOX_CLIENT_ID", "dropbox-client")
    captured = {}

    def fake_urlopen(request, timeout):
        captured["url"] = request.full_url
        captured["body"] = request.data.decode("utf-8")
        return FakeResponse({"access_token": "access", "refresh_token": "refresh"})

    monkeypatch.setattr(connectors.urllib.request, "urlopen", fake_urlopen)

    token = connectors.exchange_oauth_code(
        "dropbox",
        "authorization-code",
        "http://localhost:8501",
        "verifier",
    )

    assert token["access_token"] == "access"
    assert "code=authorization-code" in captured["body"]
    assert "code_verifier=verifier" in captured["body"]
    assert "client_secret" not in captured["body"]


def test_google_oauth_manifest_imports_only_downloadable_readable_files(monkeypatch):
    monkeypatch.setattr(
        connectors,
        "_authorized_json",
        lambda url, token: {
            "files": [
                {
                    "id": "1",
                    "name": "notes.txt",
                    "mimeType": "text/plain",
                    "modifiedTime": "2026-12-30T10:00:00Z",
                    "capabilities": {"canDownload": True},
                },
                {
                    "id": "2",
                    "name": "blocked.txt",
                    "mimeType": "text/plain",
                    "capabilities": {"canDownload": False},
                },
            ]
        },
    )
    monkeypatch.setattr(connectors, "_authorized_bytes", lambda *args, **kwargs: b"hello from drive")

    manifest = connectors.fetch_oauth_manifest("google_drive", "access", "alice", "drive")

    assert manifest["workspace_id"] == "alice"
    assert [item["name"] for item in manifest["items"]] == ["notes.txt"]
    assert manifest["items"][0]["permissions"] == ["read"]
