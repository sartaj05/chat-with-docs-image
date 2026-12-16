"""Run a bounded concurrent HTTP load test against a deployment.

Streamlit's browser session is WebSocket-based; this tool intentionally measures
the HTTP health/root surface and accepts an optional session cookie for protected
HTTP routes without printing the cookie.
"""

from __future__ import annotations

import argparse
import json
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Dict


def run_load_test(
    url: str,
    requests: int = 100,
    workers: int = 10,
    timeout: float = 10.0,
    cookie: str = "",
) -> Dict[str, Any]:
    headers = {"Cookie": cookie} if cookie else {}

    def one(_: int) -> Dict[str, Any]:
        started = time.perf_counter()
        try:
            request = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(request, timeout=timeout) as response:
                response.read(1024)
                return {
                    "ok": response.status == 200,
                    "status": response.status,
                    "latency_ms": (time.perf_counter() - started) * 1000,
                }
        except (OSError, urllib.error.URLError) as error:
            return {
                "ok": False,
                "status": None,
                "latency_ms": (time.perf_counter() - started) * 1000,
                "error": str(error)[:200],
            }

    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        results = list(pool.map(one, range(max(1, requests))))
    latencies = sorted(item["latency_ms"] for item in results)
    success = sum(item["ok"] for item in results)
    return {
        "ready": success == len(results),
        "requests": len(results),
        "success": success,
        "failures": len(results) - success,
        "p50_ms": round(latencies[len(latencies) // 2], 2),
        "p95_ms": round(latencies[int((len(latencies) - 1) * 0.95)], 2),
        "max_ms": round(latencies[-1], 2),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", required=True)
    parser.add_argument("--requests", type=int, default=100)
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--timeout", type=float, default=10.0)
    parser.add_argument("--cookie", default="", help="Optional browser session cookie; never printed")
    args = parser.parse_args()
    report = run_load_test(args.url, args.requests, args.workers, args.timeout, args.cookie)
    print(json.dumps(report, indent=2))
    return 0 if report["ready"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
