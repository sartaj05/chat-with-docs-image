"""Run pending PostgreSQL migrations for the production deployment."""

from dotenv import load_dotenv

from chat_with_docs.durable_storage import DurableStorage, DurableStorageError


def main() -> int:
    load_dotenv()
    storage = DurableStorage()
    if not storage.postgres_enabled:
        raise SystemExit(
            "DURABLE_STORAGE_MODE must be 'postgres' or 'dual-write' and DATABASE_URL must be set."
        )
    try:
        applied = storage.apply_migrations()
    except DurableStorageError as error:
        raise SystemExit(str(error)) from error

    if applied:
        print(f"Applied migrations: {', '.join(applied)}")
    else:
        print("Database is already up to date.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
