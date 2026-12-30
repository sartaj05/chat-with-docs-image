"""Render Background Worker entrypoint for the RQ document queue."""

import os

from chat_with_docs.healthcheck import run_health_checks
from chat_with_docs.observability import initialize_observability


def main() -> None:
    initialize_observability("worker")
    health = run_health_checks(require_queue=True)
    if not health["ready"]:
        failed = [
            f"{name}: {result['message']}"
            for name, result in health["checks"].items()
            if result["required"] and result["status"] != "ok"
        ]
        raise SystemExit("Worker readiness check failed: " + "; ".join(failed))
    from redis import Redis
    from rq import Queue, Worker

    connection = Redis.from_url(os.environ["REDIS_URL"], decode_responses=False)
    queue_name = os.getenv("RQ_QUEUE_NAME", "document-processing")
    worker = Worker([Queue(queue_name, connection=connection)], connection=connection)
    worker.work(with_scheduler=False)


if __name__ == "__main__":
    main()
