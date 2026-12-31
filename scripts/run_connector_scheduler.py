"""Run due OAuth connector syncs outside the Streamlit browser session.

Run once from cron/Render:
    python -m scripts.run_connector_scheduler --once

Run as a long-lived worker:
    python -m scripts.run_connector_scheduler --loop-seconds 60
"""

from __future__ import annotations

import argparse
import json
import os
import time
from typing import Any, Dict, List

from chat_with_docs.connector_scheduler import load_sync_schedule, sync_is_due
from chat_with_docs.connector_tokens import (
    connector_token_expiry,
    load_connector_token,
    save_connector_token,
)
from chat_with_docs.connectors import refresh_oauth_token
from chat_with_docs.workspace_features import utc_now_iso


def _workspace_name(path: str) -> str:
    return os.path.basename(os.path.normpath(path))


def run_once(workspaces_dir: str, *, now: Any = None) -> Dict[str, Any]:
    """Process all due schedules and return a machine-readable run report."""

    import streamlit as st
    import app

    processed: List[Dict[str, Any]] = []
    skipped: List[Dict[str, Any]] = []
    if not os.path.isdir(workspaces_dir):
        return {"processed": processed, "skipped": skipped, "workspace_count": 0}

    workspace_paths = [
        os.path.join(workspaces_dir, name)
        for name in sorted(os.listdir(workspaces_dir))
        if os.path.isdir(os.path.join(workspaces_dir, name))
    ]
    for workspace_path in workspace_paths:
        workspace_id = _workspace_name(workspace_path)
        state_path = os.path.join(workspace_path, app.CONNECTOR_SYNC_STATE_JSON)
        token_path = os.path.join(workspace_path, app.CONNECTOR_TOKEN_VAULT_JSON)
        for schedule in load_sync_schedule(state_path):
            if not sync_is_due(schedule, now):
                continue
            provider = str(schedule.get("provider", ""))
            collection = str(schedule.get("collection", ""))
            token = load_connector_token(
                token_path,
                provider=provider,
                workspace_id=workspace_id,
                collection=collection,
            )
            if not token:
                skipped.append({
                    "workspace": workspace_id,
                    "provider": provider,
                    "collection": collection,
                    "reason": "encrypted connector token unavailable",
                })
                continue

            expiry = connector_token_expiry(
                token_path,
                provider=provider,
                workspace_id=workspace_id,
                collection=collection,
            )
            if expiry and expiry <= time.time() + 60 and token.get("refresh_token"):
                token = refresh_oauth_token(provider, token["refresh_token"])
                save_connector_token(
                    token_path,
                    provider=provider,
                    workspace_id=workspace_id,
                    collection=collection,
                    token=token,
                )

            st.session_state.authenticated_user = workspace_id
            st.session_state.active_workspace_id = str(schedule.get("workspace_id") or workspace_id)
            try:
                report, changed_count = app.run_scheduled_connector_sync(
                    provider,
                    token["access_token"],
                    collection,
                    schedule,
                )
                processed.append({
                    "workspace": workspace_id,
                    "provider": provider,
                    "collection": collection,
                    "changed_count": changed_count,
                    "rejected_count": len(report.get("rejected", [])),
                    "completed_at": utc_now_iso(),
                })
            except Exception as error:
                skipped.append({
                    "workspace": workspace_id,
                    "provider": provider,
                    "collection": collection,
                    "reason": str(error),
                })
    return {
        "processed": processed,
        "skipped": skipped,
        "workspace_count": len(workspace_paths),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run due OAuth connector sync jobs.")
    parser.add_argument("--once", action="store_true", help="Run one scheduler pass and exit.")
    parser.add_argument(
        "--loop-seconds",
        type=int,
        default=0,
        help="Keep running and poll at this interval; omitted means one pass.",
    )
    parser.add_argument("--workspaces-dir", default=os.getenv("WORKSPACES_DIR", "workspaces"))
    args = parser.parse_args()

    while True:
        report = run_once(args.workspaces_dir)
        print(json.dumps(report, ensure_ascii=False), flush=True)
        if args.once or args.loop_seconds <= 0:
            break
        time.sleep(max(5, args.loop_seconds))


if __name__ == "__main__":
    main()
