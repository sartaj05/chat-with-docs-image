"""Validate a live Redis/RQ worker with one success and one failure probe."""

from __future__ import annotations

import argparse
import json
import os
import time
from typing import Any, Dict


def run_queue_validation(wait_seconds: float = 30.0) -> Dict[str, Any]:
    redis_url = os.getenv("REDIS_URL", "").strip()
    if not redis_url:
        return {"ready": False, "error": "REDIS_URL is not configured."}
    try:
        from redis import Redis
        from rq import Queue
    except ImportError as error:
        return {"ready": False, "error": f"Queue dependencies are unavailable: {error}"}

    connection = Redis.from_url(redis_url, decode_responses=False)
    if not connection.ping():
        return {"ready": False, "error": "Redis ping failed."}
    queue = Queue(os.getenv("RQ_QUEUE_NAME", "document-processing"), connection=connection)
    success_job = queue.enqueue(
        "chat_with_docs.worker_tasks.queue_health_probe",
        False,
        result_ttl=300,
        failure_ttl=300,
    )
    failure_job = queue.enqueue(
        "chat_with_docs.worker_tasks.queue_health_probe",
        True,
        result_ttl=300,
        failure_ttl=300,
    )

    deadline = time.monotonic() + max(1.0, wait_seconds)
    while time.monotonic() < deadline:
        success_status = success_job.get_status(refresh=True)
        failure_status = failure_job.get_status(refresh=True)
        if success_status == "finished" and failure_status == "failed":
            return {
                "ready": True,
                "success_job": success_job.id,
                "failure_job": failure_job.id,
                "success_status": success_status,
                "failure_status": failure_status,
            }
        time.sleep(0.25)

    return {
        "ready": False,
        "success_job": success_job.id,
        "failure_job": failure_job.id,
        "success_status": success_job.get_status(refresh=True),
        "failure_status": failure_job.get_status(refresh=True),
        "error": "Worker did not finish both probes before the timeout.",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wait-seconds", type=float, default=30.0)
    args = parser.parse_args()
    report = run_queue_validation(args.wait_seconds)
    print(json.dumps(report, indent=2))
    return 0 if report["ready"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
