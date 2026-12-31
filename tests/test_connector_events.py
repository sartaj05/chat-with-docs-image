import hashlib
import hmac
import json

from chat_with_docs.connector_events import handle_connector_event, verify_event_signature
from chat_with_docs.workspace_features import write_json


def test_signed_connector_event_wakes_matching_schedule(tmp_path):
    path = tmp_path / "schedules.json"
    write_json(path, [{"provider": "Google Drive", "collection": "research", "workspace_id": "workspace-a", "last_sync_at": "old"}])
    body = b'{"provider":"Google Drive","collection":"research","workspace_id":"workspace-a","event_type":"file.updated"}'
    signature = hmac.new(b"secret", body, hashlib.sha256).hexdigest()
    assert verify_event_signature(body, "sha256=" + signature, "secret") is True
    result = handle_connector_event(path, json.loads(body))
    assert result["matched_schedules"] == 1


def test_invalid_signature_is_rejected():
    assert verify_event_signature(b"{}", "bad", "secret") is False
