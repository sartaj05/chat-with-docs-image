import pytest

from durable_storage import (
    DurableStorage,
    DurableStorageError,
    safe_object_part,
    vector_literal,
)


def test_durable_storage_defaults_to_local_mode(monkeypatch):
    monkeypatch.delenv("DURABLE_STORAGE_MODE", raising=False)
    monkeypatch.delenv("DATABASE_URL", raising=False)
    monkeypatch.delenv("R2_ENDPOINT_URL", raising=False)
    monkeypatch.delenv("R2_BUCKET_NAME", raising=False)
    monkeypatch.delenv("R2_ACCESS_KEY_ID", raising=False)
    monkeypatch.delenv("R2_SECRET_ACCESS_KEY", raising=False)

    storage = DurableStorage()

    assert storage.status() == {
        "mode": "local",
        "postgres_configured": False,
        "r2_configured": False,
    }


def test_vector_and_object_key_helpers():
    storage = DurableStorage()

    assert vector_literal([1, 2.5, 3]) == "[1.0,2.5,3.0]"
    assert safe_object_part("folder name/report?.pdf") == "folder_name_report_.pdf"
    assert storage.object_key("alice@example.com", "research notes", "sources", "my file.pdf") == (
        "alice_example.com/research_notes/sources/my_file.pdf"
    )


def test_vector_dimension_contract(monkeypatch):
    monkeypatch.setenv("VECTOR_DIMENSIONS", "3")
    storage = DurableStorage()

    assert storage.vector_dimensions == 3
    assert vector_literal([1, 2.5, 3], expected_dimensions=3) == "[1.0,2.5,3.0]"
    with pytest.raises(DurableStorageError, match="Embedding dimension mismatch"):
        vector_literal([1, 2], expected_dimensions=storage.vector_dimensions)


def test_migration_files_are_ordered_and_parameterized():
    storage = DurableStorage()
    migration_files = storage.migration_files()

    assert [path.name for path in migration_files] == [
        "001_initial_schema.sql",
        "002_fixed_vector_dimensions.sql",
    ]
    assert "{{VECTOR_DIMENSIONS}}" in migration_files[0].read_text(encoding="utf-8")


def test_auth0_subject_maps_to_stable_workspace_user_id():
    first = DurableStorage.identity_user_id("auth0|user-123")
    second = DurableStorage.identity_user_id("auth0|user-123")

    assert first == second
    assert first.startswith("usr_")
    assert len(first) == 36
