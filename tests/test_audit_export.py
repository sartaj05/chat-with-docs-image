import json
import sqlite3

import app


def test_audit_export_supports_actor_and_date_filters(monkeypatch, tmp_path):
    auth_db = tmp_path / "auth.db"
    monkeypatch.setattr(app, "AUTH_DB", str(auth_db))
    monkeypatch.setattr(app, "USERS_FILE", str(tmp_path / "users.json"))
    app.initialize_auth_database()
    with sqlite3.connect(auth_db) as connection:
        connection.execute(
            "INSERT INTO audit_events(username, action, target, details, created_at) VALUES (?, ?, ?, ?, ?)",
            ("alice", "login_success", "", "{}", "2026-12-29T10:00:00Z"),
        )
        connection.execute(
            "INSERT INTO audit_events(username, action, target, details, created_at) VALUES (?, ?, ?, ?, ?)",
            ("bob", "document_exported", "report", '{"scope": "selected"}', "2026-12-30T10:00:00Z"),
        )
        connection.commit()

    payload, file_name, mime = app.export_audit_events(
        actor="bob",
        date_from="2026-12-30",
        date_to="2026-12-30",
        output_format="json",
    )

    events = json.loads(payload.decode("utf-8"))
    assert file_name == "audit-log.json"
    assert mime == "application/json"
    assert len(events) == 1
    assert events[0]["username"] == "bob"

    csv_payload, csv_name, csv_mime = app.export_audit_events(output_format="csv")
    assert csv_name == "audit-log.csv"
    assert csv_mime == "text/csv"
    assert "document_exported" in csv_payload.decode("utf-8")
