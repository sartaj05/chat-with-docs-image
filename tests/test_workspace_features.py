import io
import json
import zipfile

from scripts.deployment_smoke_test import run_smoke_test
from scripts.staging_validation import run_staging_validation
from chat_with_docs.workspace_features import (
    append_collection_version,
    compare_version_manifests,
    build_version_restore_preview,
    duplicate_uploads,
    list_collection_versions,
    read_json,
    restore_collection_version,
    save_comparison,
    sha256_bytes,
    upsert_bookmark,
    upsert_named_search,
    verify_backup,
)


def test_version_history_records_and_restores_documents(tmp_path):
    path = tmp_path / "versions.json"
    documents = [{"page_content": "alpha", "metadata": {"file_name": "a.txt", "file_type": "TXT"}}]

    version = append_collection_version(path, documents)

    assert version["document_count"] == 1
    assert list_collection_versions(path)[0]["files"][0]["content_sha256"]
    assert restore_collection_version(path, version["version_id"]) == documents


def test_version_manifest_comparison_reports_added_changed_and_removed_files():
    previous = [
        {"file_name": "same.txt", "content_sha256": "a"},
        {"file_name": "old.txt", "content_sha256": "b"},
        {"file_name": "changed.txt", "content_sha256": "c"},
    ]
    current = [
        {"file_name": "same.txt", "content_sha256": "a"},
        {"file_name": "new.txt", "content_sha256": "d"},
        {"file_name": "changed.txt", "content_sha256": "e"},
    ]

    result = compare_version_manifests(previous, current)

    assert result == {
        "added": ["new.txt"],
        "removed": ["old.txt"],
        "changed": ["changed.txt"],
        "unchanged": ["same.txt"],
    }


def test_version_restore_preview_contains_file_changes_and_text_diff():
    previous = {
        "files": [{"file_name": "policy.txt", "content_sha256": "old"}],
        "documents": [{"page_content": "Retention: 30 days", "metadata": {"file_name": "policy.txt"}}],
    }
    current = {
        "files": [
            {"file_name": "policy.txt", "content_sha256": "new"},
            {"file_name": "new.txt", "content_sha256": "new-file"},
        ],
        "documents": [
            {"page_content": "Retention: 90 days", "metadata": {"file_name": "policy.txt"}},
            {"page_content": "Added", "metadata": {"file_name": "new.txt"}},
        ],
    }

    preview = build_version_restore_preview(previous, current)

    assert preview["changes"]["changed"] == ["policy.txt"]
    assert preview["changes"]["added"] == ["new.txt"]
    assert "Retention: 90 days" in preview["diffs"]["policy.txt"]


def test_duplicate_uploads_uses_content_hashes():
    digest = sha256_bytes(b"same content")

    assert duplicate_uploads({"old.txt": {"sha256": digest}}, {"new.txt": digest}) == {
        "new.txt": "old.txt"
    }
    assert duplicate_uploads({"old.txt": {"sha256": digest}}, {"old.txt": digest}) == {}


def test_saved_searches_bookmarks_and_comparisons_are_persistent(tmp_path):
    search_path = tmp_path / "saved_searches.json"
    bookmark_path = tmp_path / "bookmarks.json"
    comparison_path = tmp_path / "comparisons.json"

    upsert_named_search(search_path, "Security", "retention", {"tag": "security"}, "default", "Current Collection")
    upsert_bookmark(bookmark_path, {"collection_name": "default", "file_name": "rules.txt", "page": 2})
    saved = save_comparison(comparison_path, {"old_name": "a.txt", "new_name": "b.txt", "diff_text": "-a\n+b"})

    assert read_json(search_path, [])[0]["name"] == "Security"
    assert read_json(bookmark_path, [])[0]["file_name"] == "rules.txt"
    assert read_json(comparison_path, [])[0]["comparison_id"] == saved["comparison_id"]


def test_backup_verification_accepts_collection_backup(tmp_path):
    path = tmp_path / "backup.zip"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("documents.json", "[]")
        archive.writestr("versions.json", "[]")

    report = verify_backup(path)

    assert report["valid"] is True
    assert report["file_count"] == 2


def test_deployment_smoke_test_reports_connection_failure():
    report = run_smoke_test("http://127.0.0.1:1", timeout=0.1)

    assert report["ready"] is False
    assert report["checks"]["health"]["ok"] is False


def test_staging_validation_requires_postgres_mode(monkeypatch):
    monkeypatch.setenv("DURABLE_STORAGE_MODE", "local")

    report = run_staging_validation()

    assert report["ready"] is False
    assert report["checks"]["storage_mode"]["status"] == "failed"
