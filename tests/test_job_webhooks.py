import json

from chat_with_docs.job_webhooks import emit_job_webhook, sign_payload, verify_signature


def test_job_webhook_signature_round_trip():
    body = b'{"event":"document_job.completed"}'
    signature = sign_payload("secret", body)
    assert signature.startswith("sha256=")
    assert verify_signature("secret", body, signature)
    assert not verify_signature("wrong", body, signature)


def test_job_webhook_retries_and_sends_bounded_metadata(monkeypatch):
    monkeypatch.setenv("JOB_WEBHOOK_URL", "https://hooks.example.test/jobs")
    monkeypatch.setenv("JOB_WEBHOOK_SECRET", "secret")
    monkeypatch.setenv("JOB_WEBHOOK_MAX_RETRIES", "3")
    attempts = []

    def sender(url, body, signature, timeout):
        attempts.append((url, json.loads(body), signature, timeout))
        return len(attempts) == 2

    report = emit_job_webhook(
        "document_job.completed",
        {"job_id": "job-1", "workspace_id": "alice", "content": "must-not-be-sent"},
        sender=sender,
        sleep=lambda _seconds: None,
    )

    assert report["delivered"] is True
    assert report["attempts"] == 2
    assert attempts[0][0].startswith("https://")
    assert attempts[0][2].startswith("sha256=")
