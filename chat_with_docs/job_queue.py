"""Redis/RQ queue integration for asynchronous document processing."""

from __future__ import annotations

import os
from typing import Any, Dict


def redis_url() -> str:
    return os.getenv("REDIS_URL", "").strip()


def queue_enabled() -> bool:
    return bool(redis_url())


def _connection():
    if not queue_enabled():
        raise RuntimeError("REDIS_URL is not configured.")
    try:
        from redis import Redis
    except ImportError as error:
        raise RuntimeError("Install redis to use the RQ queue.") from error
    return Redis.from_url(redis_url(), decode_responses=False)


def enqueue_document_processing(payload: Dict[str, Any]) -> str:
    if not queue_enabled():
        raise RuntimeError("REDIS_URL is not configured; synchronous processing is still active.")
    try:
        from rq import Queue, Retry
    except ImportError as error:
        raise RuntimeError("Install rq to use background document processing.") from error
    queue = Queue(
        name=os.getenv("RQ_QUEUE_NAME", "document-processing"),
        connection=_connection(),
        default_timeout=int(os.getenv("RQ_JOB_TIMEOUT_SECONDS", "1800")),
    )
    job = queue.enqueue(
        "chat_with_docs.worker_tasks.process_document_job",
        payload,
        job_timeout=int(os.getenv("RQ_JOB_TIMEOUT_SECONDS", "1800")),
        result_ttl=int(os.getenv("RQ_RESULT_TTL_SECONDS", "86400")),
        failure_ttl=int(os.getenv("RQ_FAILURE_TTL_SECONDS", "604800")),
        retry=Retry(max=int(os.getenv("RQ_MAX_RETRIES", "2"))),
    )
    # Keep ownership metadata separate from the job payload so status and
    # control endpoints can authorize a job without returning document data.
    job.meta.update({
        "workspace_id": str(payload.get("workspace_id", "")),
        "collection_name": str(payload.get("collection_name", "")),
        "status": "queued",
        "progress": 0,
    })
    job.save_meta()
    return job.id


def get_job_status(job_id: str) -> Dict[str, Any]:
    if not queue_enabled():
        return {"id": job_id, "status": "unavailable", "message": "REDIS_URL is not configured."}
    try:
        from rq.job import Job
        job = Job.fetch(job_id, connection=_connection())
        raw_status = job.get_status(refresh=True)
        meta = dict(job.meta or {})
        status = {
            "finished": "completed",
            "started": meta.get("status", "processing"),
            "stopped": "cancelled",
            "canceled": "cancelled",
        }.get(raw_status, raw_status)
        return {
            "id": job.id,
            "status": status,
            "meta": meta,
            "result": job.result,
            "error": job.exc_info,
        }
    except Exception as error:
        return {"id": job_id, "status": "unknown", "message": str(error)}


def retry_document_processing(job_id: str) -> str:
    """Re-enqueue a failed job with the original payload."""
    if not queue_enabled():
        raise RuntimeError("REDIS_URL is not configured.")
    try:
        from rq.job import Job
    except ImportError as error:
        raise RuntimeError("Install rq to retry background document processing.") from error
    job = Job.fetch(job_id, connection=_connection())
    if job.get_status(refresh=True) != "failed":
        raise RuntimeError("Only failed document jobs can be retried.")
    if not job.args:
        raise RuntimeError("The failed job has no retryable payload.")
    return enqueue_document_processing(job.args[0])


def cancel_document_processing(job_id: str) -> str:
    """Cancel a queued or active RQ document job."""
    if not queue_enabled():
        raise RuntimeError("REDIS_URL is not configured.")
    try:
        from rq.job import Job
    except ImportError as error:
        raise RuntimeError("Install rq to cancel background document processing.") from error
    job = Job.fetch(job_id, connection=_connection())
    status = job.get_status(refresh=True)
    if status in {"finished", "failed", "stopped", "canceled"}:
        raise RuntimeError("Only queued or active document jobs can be cancelled.")
    job.cancel()
    return job.id


def update_job_progress(status: str, progress: int, message: str = "") -> None:
    try:
        from rq import get_current_job
        job = get_current_job()
        if job is None:
            return
        job.meta.update({"status": status, "progress": max(0, min(100, progress)), "message": message})
        job.save_meta()
    except Exception:
        # Progress reporting must never fail the processing job.
        return
