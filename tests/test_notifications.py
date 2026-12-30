from chat_with_docs.notifications import (
    add_notification,
    list_notifications,
    mark_all_notifications_read,
    mark_notification_read,
    unread_count,
)


def test_notifications_deduplicate_and_mark_read(tmp_path):
    path = tmp_path / "notifications.json"
    first = add_notification(
        path,
        recipient="Alice",
        workspace_id="workspace-1",
        kind="mention",
        title="Bob mentioned you",
        body="Please review this.",
        dedupe_key="comment-1:alice",
    )
    duplicate = add_notification(
        path,
        recipient="alice",
        workspace_id="workspace-1",
        kind="mention",
        title="Duplicate",
        dedupe_key="comment-1:alice",
    )

    assert duplicate["notification_id"] == first["notification_id"]
    assert unread_count(path, "alice", "workspace-1") == 1
    assert len(list_notifications(path, recipient="alice", workspace_id="workspace-1")) == 1
    assert mark_notification_read(path, first["notification_id"])
    assert unread_count(path, "alice", "workspace-1") == 0


def test_mark_all_notifications_read_is_workspace_scoped(tmp_path):
    path = tmp_path / "notifications.json"
    add_notification(path, recipient="alice", workspace_id="one", kind="job", title="Failed")
    add_notification(path, recipient="alice", workspace_id="two", kind="job", title="Failed")

    assert mark_all_notifications_read(path, "alice", "one") == 1
    assert unread_count(path, "alice", "one") == 0
    assert unread_count(path, "alice", "two") == 1
