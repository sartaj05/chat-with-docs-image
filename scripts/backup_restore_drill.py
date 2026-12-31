"""Run an automated backup/restore round trip and emit a machine-readable report."""

from __future__ import annotations

import argparse
import json

from scripts.r2_backup_restore_test import run_r2_round_trip


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", help="Optional JSON report path")
    args = parser.parse_args()
    try:
        report = run_r2_round_trip()
    except Exception as error:
        report = {"ready": False, "error": str(error)[:500]}
    rendered = json.dumps(report, indent=2)
    print(rendered)
    if args.output:
        with open(args.output, "w", encoding="utf-8") as file:
            file.write(rendered + "\n")
    return 0 if report.get("ready") else 1


if __name__ == "__main__":
    raise SystemExit(main())
