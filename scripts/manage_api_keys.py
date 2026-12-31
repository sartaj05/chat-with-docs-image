"""Create, inspect, revoke, and rotate API keys without exposing stored secrets."""

from __future__ import annotations

import argparse
import json
import time

from chat_with_docs.api_keys import (
    api_key_store_path,
    create_api_key,
    list_api_keys,
    revoke_api_key,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--store", default=api_key_store_path())
    subparsers = parser.add_subparsers(dest="command", required=True)

    create = subparsers.add_parser("create")
    create.add_argument("--username", required=True)
    create.add_argument("--workspace-id", required=True)
    create.add_argument("--role", default="viewer", choices=["viewer", "editor", "admin", "owner"])
    create.add_argument("--scope", action="append", dest="scopes", help="Restrict key to a scope; repeat for multiple scopes")
    create.add_argument("--expires-days", type=int, default=0)

    listing = subparsers.add_parser("list")
    listing.add_argument("--include-revoked", action="store_true")

    revoke = subparsers.add_parser("revoke")
    revoke.add_argument("key_id")

    rotate = subparsers.add_parser("rotate")
    rotate.add_argument("key_id")
    rotate.add_argument("--expires-days", type=int, default=0)

    args = parser.parse_args()
    if args.command == "create":
        expires_at = time.time() + args.expires_days * 86400 if args.expires_days > 0 else None
        raw_key, record = create_api_key(
            args.store,
            username=args.username,
            workspace_id=args.workspace_id,
            role=args.role,
            scopes=args.scopes,
            expires_at=expires_at,
        )
        print(json.dumps({"api_key": raw_key, **record}, indent=2))
        return 0
    if args.command == "list":
        print(json.dumps(list_api_keys(args.store, include_revoked=args.include_revoked), indent=2))
        return 0
    if args.command == "revoke":
        return 0 if revoke_api_key(args.store, args.key_id) else 1
    if args.command == "rotate":
        records = list_api_keys(args.store, include_revoked=True)
        record = next((item for item in records if item.get("key_id") == args.key_id), None)
        if not record or not revoke_api_key(args.store, args.key_id):
            return 1
        expires_at = time.time() + args.expires_days * 86400 if args.expires_days > 0 else None
        raw_key, new_record = create_api_key(
            args.store,
            username=record["username"],
            workspace_id=record["workspace_id"],
            role=record.get("role", "viewer"),
            scopes=record.get("scopes"),
            expires_at=expires_at,
        )
        print(json.dumps({"api_key": raw_key, **new_record}, indent=2))
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
