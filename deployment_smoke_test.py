"""Run a safe HTTP smoke test against a deployed Streamlit instance.

Usage:
    python deployment_smoke_test.py --url https://your-app.example.com
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.error
import urllib.request
from typing import Any, Dict


def probe(url: str, timeout: float) -> Dict[str, Any]:
    started = time.perf_counter()
    try:
        with urllib.request.urlopen(url, timeout=timeout) as response:
            body = response.read(4096).decode("utf-8", errors="replace")
            return {
                "ok": response.status == 200,
                "status": response.status,
                "latency_ms": round((time.perf_counter() - started) * 1000, 2),
                "body_preview": body[:200],
            }
    except (OSError, urllib.error.URLError) as error:
        return {
            "ok": False,
            "status": None,
            "latency_ms": round((time.perf_counter() - started) * 1000, 2),
            "error": str(error)[:300],
        }


def run_smoke_test(base_url: str, timeout: float = 10.0) -> Dict[str, Any]:
    base_url = base_url.rstrip("/")
    health = probe(f"{base_url}/_stcore/health", timeout)
    root = probe(base_url, timeout)
    health["ok"] = health["ok"] and health.get("body_preview") == "ok"
    root["ok"] = root["ok"] and "streamlit" in root.get("body_preview", "").lower()
    return {
        "ready": health["ok"] and root["ok"],
        "base_url": base_url,
        "checks": {"health": health, "root": root},
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", required=True, help="Deployed app base URL")
    parser.add_argument("--timeout", type=float, default=10.0)
    args = parser.parse_args()
    report = run_smoke_test(args.url, timeout=max(0.1, args.timeout))
    print(json.dumps(report, indent=2))
    return 0 if report["ready"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
