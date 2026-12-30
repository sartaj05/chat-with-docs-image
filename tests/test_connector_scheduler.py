from datetime import datetime, timedelta, timezone

from chat_with_docs.connector_scheduler import (
    filter_manifest_delta,
    get_sync_schedule,
    save_sync_schedule,
    sync_is_due,
)


def test_connector_schedule_is_due_and_delta_filters_changed_items(tmp_path):
    path = tmp_path / "connector_sync_state.json"
    schedule = save_sync_schedule(
        str(path),
        provider="google_drive",
        collection="drive",
        interval_minutes=15,
        last_sync_at="2026-12-30T10:00:00+00:00",
    )
    now = datetime(2026, 12, 30, 10, 16, tzinfo=timezone.utc)

    assert get_sync_schedule(str(path), "google_drive", "drive")["interval_minutes"] == 15
    assert sync_is_due(schedule, now)
    delta = filter_manifest_delta(
        {
            "provider": "google_drive",
            "workspace_id": "alice",
            "collection": "drive",
            "items": [
                {"id": "old", "updated_at": "2026-12-30T09:59:00Z"},
                {"id": "new", "updated_at": "2026-12-30T10:01:00Z"},
                {"id": "missing-date"},
            ],
        },
        schedule["last_sync_at"],
    )

    assert delta["delta"] is True
    assert [item["id"] for item in delta["items"]] == ["new", "missing-date"]
