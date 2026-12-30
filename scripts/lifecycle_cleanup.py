"""Run retention and orphan-object cleanup for durable production storage."""

from __future__ import annotations

import argparse
import json

from dotenv import load_dotenv

from chat_with_docs.durable_storage import DurableStorage, DurableStorageError


def main() -> int:
    load_dotenv()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="Report cleanup candidates without deleting anything.")
    parser.add_argument("--orphan-limit", type=int, default=1000)
    args = parser.parse_args()
    storage = DurableStorage()
    if not storage.postgres_enabled:
        raise SystemExit("DURABLE_STORAGE_MODE must be 'postgres' or 'dual-write' and DATABASE_URL must be set.")
    try:
        report = storage.cleanup_data_lifecycle(orphan_limit=max(1, args.orphan_limit), dry_run=args.dry_run)
    except DurableStorageError as error:
        raise SystemExit(str(error)) from error
    print(json.dumps(report, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
