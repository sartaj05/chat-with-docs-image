import pytest

from chat_with_docs.durable_storage import (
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
        "003_workspace_features.sql",
        "004_chat_threads.sql",
        "005_notifications_and_share_links.sql",
    ]
    assert "{{VECTOR_DIMENSIONS}}" in migration_files[0].read_text(encoding="utf-8")


def test_auth0_subject_maps_to_stable_workspace_user_id():
    first = DurableStorage.identity_user_id("auth0|user-123")
    second = DurableStorage.identity_user_id("auth0|user-123")

    assert first == second
    assert first.startswith("usr_")
    assert len(first) == 36


def test_r2_put_and_get_bytes_use_checksum_metadata(monkeypatch):
    monkeypatch.setenv("R2_ENDPOINT_URL", "https://r2.example")
    monkeypatch.setenv("R2_BUCKET_NAME", "docs")
    monkeypatch.setenv("R2_ACCESS_KEY_ID", "access")
    monkeypatch.setenv("R2_SECRET_ACCESS_KEY", "secret")

    class Body:
        def __init__(self, value):
            self.value = value

        def read(self):
            return self.value

    class FakeR2:
        def __init__(self):
            self.objects = {}
            self.put_calls = []

        def put_object(self, **kwargs):
            self.put_calls.append(kwargs)
            self.objects[kwargs["Key"]] = kwargs["Body"]

        def get_object(self, **kwargs):
            return {"Body": Body(self.objects[kwargs["Key"]])}

    storage = DurableStorage()
    fake = FakeR2()
    storage._r2_client = fake

    storage.put_bytes("workspace/default/sources/a.txt", b"hello", content_type="text/plain")

    assert storage.get_bytes("workspace/default/sources/a.txt") == b"hello"
    assert fake.put_calls[0]["Metadata"]["sha256"]
