"""Probe the deployed Streamlit health endpoint and alert on outages."""

from __future__ import annotations

import argparse
import json
import os
import sys

from monitoring.uptime_monitor import run_uptime_monitor


def main() -> int:
    parser = argparse.ArgumentParser(description="Run a health probe with optional webhook alerting.")
    parser.add_argument("--url", default=os.getenv("UPTIME_URL", ""))
    parser.add_argument("--webhook", default=os.getenv("UPTIME_ALERT_WEBHOOK", ""))
    parser.add_argument("--state-file", default=os.getenv("UPTIME_STATE_FILE", "monitoring/uptime_state.json"))
    parser.add_argument("--timeout", type=float, default=float(os.getenv("UPTIME_TIMEOUT_SECONDS", "10")))
    args = parser.parse_args()
    if not args.url.strip():
        print("UPTIME_URL is not configured; uptime monitor skipped.", file=sys.stderr)
        return 0
    report = run_uptime_monitor(
        args.url,
        args.state_file,
        webhook_url=args.webhook,
        timeout=max(1.0, args.timeout),
    )
    print(json.dumps(report, ensure_ascii=False))
    return 0 if report.get("healthy") else 1


if __name__ == "__main__":
    raise SystemExit(main())
