import sqlite3

import app


def test_workspace_activity_feed_can_filter_local_audit_events(monkeypatch, tmp_path):
    auth_db = tmp_path / "auth.db"
    monkeypatch.setattr(app, "AUTH_DB", str(auth_db))
    monkeypatch.setattr(app, "USERS_FILE", str(tmp_path / "users.json"))
    app.initialize_auth_database()
    with sqlite3.connect(auth_db) as connection:
        connection.executemany(
            "INSERT INTO audit_events(username, action, target, details, created_at) VALUES (?, ?, ?, ?, ?)",
            [
                ("alice", "workspace_comment_added", "comment-1", "{}", "2026-12-30T10:00:00Z"),
                ("bob", "collection_exported", "research", "{}", "2026-12-30T09:00:00Z"),
            ],
        )
        connection.commit()

    events = app.load_workspace_activity_events(limit=10, action="collection_exported")

    assert len(events) == 1
    assert events[0]["username"] == "bob"
