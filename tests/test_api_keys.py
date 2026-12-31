from chat_with_docs.api_keys import (
    create_api_key,
    list_api_keys,
    resolve_api_key,
    revoke_api_key,
    touch_api_key,
)


def test_api_key_lifecycle_stores_only_digest_and_supports_expiry(tmp_path):
    path = tmp_path / "api_keys.json"
    raw_key, record = create_api_key(
        str(path),
        username="alice",
        workspace_id="workspace-a",
        role="editor",
        expires_at=200,
        raw_key="test-secret",
    )
    assert raw_key == "test-secret"
    assert record["key_id"].startswith("key_")
    assert "test-secret" not in path.read_text(encoding="utf-8")
    assert resolve_api_key(str(path), raw_key, now=100)["workspace_id"] == "workspace-a"
    assert resolve_api_key(str(path), raw_key, now=201) is None


def test_api_key_touch_and_revoke(tmp_path):
    path = tmp_path / "api_keys.json"
    raw_key, record = create_api_key(
        str(path), username="alice", workspace_id="alice", raw_key="revoke-me"
    )
    assert touch_api_key(str(path), raw_key)
    assert list_api_keys(str(path))[0]["last_used_at"]
    assert revoke_api_key(str(path), record["key_id"])
    assert resolve_api_key(str(path), raw_key) is None


def test_api_key_scopes_default_from_role_and_can_be_restricted(tmp_path):
    path = tmp_path / "api_keys.json"
    _, editor = create_api_key(path, username="alice", workspace_id="workspace-a", role="editor")
    _, restricted = create_api_key(
        path,
        username="bob",
        workspace_id="workspace-b",
        role="editor",
        scopes=["documents:read"],
    )
    assert "documents:write" in editor["scopes"]
    assert restricted["scopes"] == ["documents:read"]
