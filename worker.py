"""Render Background Worker entrypoint for the RQ document queue."""

import os

from observability import initialize_observability


def main() -> None:
    initialize_observability("worker")
    if not os.getenv("REDIS_URL", "").strip():
        raise SystemExit("REDIS_URL is required to start the document worker.")
    from redis import Redis
    from rq import Queue, Worker

    connection = Redis.from_url(os.environ["REDIS_URL"], decode_responses=False)
    queue_name = os.getenv("RQ_QUEUE_NAME", "document-processing")
    worker = Worker([Queue(queue_name, connection=connection)], connection=connection)
    worker.work(with_scheduler=False)


if __name__ == "__main__":
    main()
