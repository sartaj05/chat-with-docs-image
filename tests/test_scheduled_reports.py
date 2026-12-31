from datetime import datetime, timezone

from chat_with_docs.scheduled_reports import build_report, due_schedules, mark_sent, save_schedule


def test_report_schedule_is_due_and_marks_sent(tmp_path):
    path = tmp_path / "reports.json"
    schedule = save_schedule(path, workspace_id="workspace-a", recipient="a@example.com", interval_hours=24)
    due = due_schedules(path, datetime(2026, 12, 31, tzinfo=timezone.utc))
    assert due[0]["schedule_id"] == schedule["schedule_id"]
    assert mark_sent(path, schedule["schedule_id"], datetime(2026, 12, 31, tzinfo=timezone.utc)) is True
    assert due_schedules(path, datetime(2026, 12, 31, 1, tzinfo=timezone.utc)) == []


def test_report_contains_workspace_scope_and_file_count():
    report = build_report("workspace-a", "research", [{"file_name": "paper.pdf"}])
    assert "workspace-a" in report
    assert "Indexed files: 1" in report
