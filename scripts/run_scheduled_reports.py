"""Send due workspace usage reports; safe to run from a cron service."""

from __future__ import annotations

import argparse
import json

import app
from chat_with_docs.notification_preferences import send_notification_email
from chat_with_docs.scheduled_reports import build_report, due_schedules, mark_sent


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--store", default="scheduled_reports.json")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    reports = []
    for schedule in due_schedules(args.store):
        with app._workspace_context(type("Principal", (), {"username": schedule["workspace_id"], "workspace_id": schedule["workspace_id"], "role": "owner"})()):
            collections = [schedule["collection"]] if schedule.get("collection") else app.list_collections()
            files = []
            for collection in collections:
                files.extend(app.get_collection_files(collection))
        body = build_report(schedule["workspace_id"], schedule.get("collection", ""), files)
        sent = False if args.dry_run else send_notification_email(schedule["recipient"], "Document workspace report", body)
        if sent:
            mark_sent(args.store, schedule["schedule_id"])
        reports.append({"schedule_id": schedule["schedule_id"], "recipient": schedule["recipient"], "sent": sent, "dry_run": args.dry_run})
    print(json.dumps(reports, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
