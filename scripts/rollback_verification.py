"""Verify that both current and rollback deployment URLs are healthy."""

from __future__ import annotations

import argparse
import json
from typing import Any, Dict

from scripts.deployment_smoke_test import run_smoke_test


def run_rollback_verification(current_url: str, rollback_url: str, timeout: float = 10.0) -> Dict[str, Any]:
    current = run_smoke_test(current_url, timeout)
    rollback = run_smoke_test(rollback_url, timeout)
    return {
        "ready": current["ready"] and rollback["ready"],
        "current": current,
        "rollback": rollback,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--current-url", required=True)
    parser.add_argument("--rollback-url", required=True)
    parser.add_argument("--timeout", type=float, default=10.0)
    args = parser.parse_args()
    report = run_rollback_verification(args.current_url, args.rollback_url, args.timeout)
    print(json.dumps(report, indent=2))
    return 0 if report["ready"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
