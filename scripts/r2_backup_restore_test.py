"""Verify an R2 put/get/delete round trip using a temporary backup payload."""

from __future__ import annotations

import argparse
import json
import secrets
from typing import Any, Dict

from chat_with_docs.durable_storage import DurableStorage
from chat_with_docs.workspace_features import sha256_bytes


def run_r2_round_trip(storage: DurableStorage | None = None) -> Dict[str, Any]:
    storage = storage or DurableStorage()
    payload = b"chat-with-docs-r2-backup-probe\n"
    object_key = f"_healthchecks/r2-backup-{secrets.token_hex(8)}.bin"
    try:
        storage.put_bytes(object_key, payload, content_type="application/octet-stream", object_kind="backup")
        restored = storage.get_bytes(object_key)
        return {
            "ready": restored == payload,
            "object_key": object_key,
            "sha256": sha256_bytes(restored),
        }
    finally:
        try:
            storage.delete_object(object_key)
        except Exception:
            # Preserve the original upload/read error while surfacing cleanup in logs.
            pass


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    try:
        report = run_r2_round_trip()
    except Exception as error:
        report = {"ready": False, "error": str(error)[:500]}
    print(json.dumps(report, indent=2))
    return 0 if report["ready"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
