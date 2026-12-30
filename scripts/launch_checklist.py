"""Print the public-launch checklist and local configuration gate."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any, Dict

from chat_with_docs.healthcheck import run_health_checks


def launch_gate() -> Dict[str, Any]:
    report = run_health_checks(require_queue=True)
    return {
        "ready": report["ready"] and os.getenv("ALLOW_DEGRADED_STARTUP", "false").lower() in {"0", "false", "no", "off"},
        "degraded_startup_disabled": os.getenv("ALLOW_DEGRADED_STARTUP", "false").lower() in {"0", "false", "no", "off"},
        "health": report,
        "checklist": str(Path(__file__).resolve().parents[1] / "PUBLIC_LAUNCH_CHECKLIST.md"),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    report = launch_gate()
    print(json.dumps(report, indent=2))
    return 0 if report["ready"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
