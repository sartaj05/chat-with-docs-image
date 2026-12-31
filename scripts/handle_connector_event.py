"""Process one signed connector event and wake a scheduled delta sync."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from chat_with_docs.connector_events import handle_connector_event, parse_event, verify_event_signature


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--body", required=True, help="Path to the raw webhook body")
    parser.add_argument("--signature", required=True)
    parser.add_argument("--secret", required=True)
    parser.add_argument("--schedule-store", default="connector_sync_schedules.json")
    args = parser.parse_args()
    raw_body = Path(args.body).read_bytes()
    if not verify_event_signature(raw_body, args.signature, args.secret):
        raise SystemExit("Invalid connector event signature")
    print(json.dumps(handle_connector_event(args.schedule_store, parse_event(raw_body)), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
