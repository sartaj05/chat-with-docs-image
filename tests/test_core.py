import importlib.util
import io
import json
import os
import sqlite3
import time
import zipfile

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from PIL import Image

import app
from chat_with_docs.connectors import sync_connector_manifest
from chat_with_docs.source_preview import build_source_anchor_id


class FakeEmbeddings(Embeddings):
    def embed_documents(self, texts):
        return [[float(len(text)), 1.0, 0.0] for text in texts]

    def embed_query(self, text):
        return [float(len(text)), 1.0, 0.0]


def test_password_hash_round_trip():
    stored = app.hash_password("correct horse battery staple")
    assert app.verify_password("correct horse battery staple", stored)
    assert not app.verify_password("wrong password", stored)


def test_document_diff_reports_added_text():
    diff = app.build_document_diff("payment: 10", "payment: 20")
    assert "-payment: 10" in diff
    assert "+payment: 20" in diff


def test_citation_documents_keep_source_metadata():
    source = Document(page_content="Eligibility is required.", metadata={"file_name": "rules.txt", "file_type": "TXT", "chunk": 1})
    cited = app.prepare_citation_documents([source])[0]
    assert cited.page_content.startswith("[1] rules.txt | TXT | Chunk 1")
    assert cited.metadata["file_name"] == "rules.txt"


def test_optional_ai_dependencies_are_installed():
    assert importlib.util.find_spec("langchain_ollama") is not None
    assert importlib.util.find_spec("sentence_transformers") is not None


def test_visual_comparison_detects_changed_pixels():
    original = Image.new("RGB", (10, 10), "white")
    updated = Image.new("RGB", (10, 10), "white")
    updated.putpixel((5, 5), (0, 0, 0))
    result = app.build_visual_comparison([original], [updated])
    assert result[0][1] is not None
    assert result[0][2] > 0


def test_authenticated_workspace_paths_are_isolated_with_absolute_data_dir(monkeypatch, tmp_path):
    data_dir = tmp_path / "data"
    monkeypatch.setattr(app, "WORKSPACES_DIR", str(data_dir / "workspaces"))
    monkeypatch.setattr(app, "COLLECTIONS_DIR", str(data_dir / "collections"))
    monkeypatch.setattr(app, "BACKUPS_DIR", str(data_dir / "backups"))
    app.st.session_state["authenticated_user"] = "alice"

    try:
        assert app.get_collections_dir() == os.path.join(str(data_dir), "workspaces", "alice", "collections")
        assert app.get_backups_dir() == os.path.join(str(data_dir), "workspaces", "alice", "backups")
    finally:
        app.st.session_state["authenticated_user"] = None


def test_authenticated_workspace_paths_are_isolated_between_users(monkeypatch, tmp_path):
    workspaces_dir = tmp_path / "workspaces"
    monkeypatch.setattr(app, "WORKSPACES_DIR", str(workspaces_dir))

    try:
        app.st.session_state["authenticated_user"] = "alice"
        alice_collections = app.get_collections_dir()
        alice_backups = app.get_backups_dir()

        app.st.session_state["authenticated_user"] = "bob"
        bob_collections = app.get_collections_dir()
        bob_backups = app.get_backups_dir()

        assert alice_collections != bob_collections
        assert alice_backups != bob_backups
        assert alice_collections.endswith(os.path.join("alice", "collections"))
        assert bob_collections.endswith(os.path.join("bob", "collections"))
    finally:
        app.st.session_state["authenticated_user"] = None


def test_collection_import_rebuilds_index_without_importing_pickle(monkeypatch, tmp_path):
    data_dir = tmp_path / "data"
    monkeypatch.setattr(app, "COLLECTIONS_DIR", str(data_dir / "collections"))
    monkeypatch.setattr(app, "BACKUPS_DIR", str(data_dir / "backups"))
    monkeypatch.setattr(app, "WORKSPACES_DIR", str(data_dir / "workspaces"))
    monkeypatch.setattr(app, "AUTH_DB", str(data_dir / "auth.db"))
    monkeypatch.setattr(app, "USERS_FILE", str(data_dir / "users.json"))
    monkeypatch.setattr(app, "get_embeddings", lambda: FakeEmbeddings())
    app.st.session_state["authenticated_user"] = None

    archive = io.BytesIO()
    archive.name = "collection.zip"
    with zipfile.ZipFile(archive, "w") as zip_file:
        zip_file.writestr(
            app.DOCUMENTS_JSON,
            json.dumps([{"page_content": "alpha document", "metadata": {"file_name": "alpha.txt"}}])
        )
        zip_file.writestr(app.FILE_METADATA_JSON, json.dumps({}))
        zip_file.writestr(app.CHAT_HISTORY_JSON, json.dumps([]))
        zip_file.writestr("index.pkl", b"this must never be imported")
    archive.seek(0)

    success, message = app.import_collection_zip(archive, "imported")

    assert success, message
    imported_path = data_dir / "collections" / "imported"
    assert (imported_path / "documents.json").exists()
    assert (imported_path / "index.faiss").exists()
    assert not (imported_path / "index.pkl").exists()

    store = app.load_faiss_vector_store("imported")
    assert store is not None
    assert store.similarity_search("alpha", k=1)[0].page_content == "alpha document"


def test_collection_import_rejects_unsafe_paths(monkeypatch, tmp_path):
    monkeypatch.setattr(app, "COLLECTIONS_DIR", str(tmp_path / "collections"))
    monkeypatch.setattr(app, "AUTH_DB", str(tmp_path / "auth.db"))
    monkeypatch.setattr(app, "USERS_FILE", str(tmp_path / "users.json"))
    app.st.session_state["authenticated_user"] = None

    archive = io.BytesIO()
    archive.name = "unsafe.zip"
    with zipfile.ZipFile(archive, "w") as zip_file:
        zip_file.writestr(app.DOCUMENTS_JSON, "[]")
        zip_file.writestr("../outside.txt", "blocked")
    archive.seek(0)

    success, message = app.import_collection_zip(archive, "unsafe")

    assert not success
    assert "unsafe path" in message.lower()


def test_upload_size_validation(monkeypatch):
    monkeypatch.setattr(app, "MAX_UPLOAD_SIZE_BYTES", 1024 * 1024)

    class UploadedFile:
        name = "large.txt"
        size = 1024 * 1024 + 1

    errors = app.validate_uploaded_files([UploadedFile()])

    assert errors == ["large.txt: maximum file size is 1 MB."]


def test_upload_validation_rejects_empty_and_unsupported_files():
    class UploadedFile:
        name = "notes.exe"
        size = 0

    errors = app.validate_uploaded_files([UploadedFile()])

    assert "notes.exe: file is empty." in errors
    assert any("unsupported file type" in error for error in errors)


def test_image_upload_extensions_are_supported_for_ocr():
    assert app.is_image_upload_name("scan.tiff")
    assert app.is_image_upload_name("receipt.webp")
    assert app.is_image_upload_name("photo.bmp")
    assert not app.is_image_upload_name("notes.pdf")


def test_summary_state_is_initialized_for_rerun_persistence():
    app.st.session_state.pop("last_summary_result", None)

    app.initialize_session_state()

    assert app.st.session_state.last_summary_result is None


def test_comparison_accepts_the_same_supported_formats_as_uploads():
    assert "tiff" in app.SUPPORTED_UPLOAD_TYPES
    assert "webp" in app.SUPPORTED_UPLOAD_TYPES
    assert "bmp" in app.SUPPORTED_UPLOAD_TYPES


def test_hybrid_search_normalizes_and_rejects_blank_queries():
    assert app.normalize_search_query("  payment   terms ") == "payment terms"
    assert app.hybrid_search_documents("missing", "   ") == []


def test_source_anchor_ids_are_stable_between_reruns():
    first = build_source_anchor_id("research", "notes.txt | TXT | Chunk 1", 1)
    second = build_source_anchor_id("research", "notes.txt | TXT | Chunk 1", 1)

    assert first == second
    assert first.startswith("source-1-")


def test_document_chat_returns_a_clear_no_source_answer(monkeypatch):
    monkeypatch.setattr(app, "search_documents", lambda **_: [])

    answer, sources = app.answer_user_question("research", "missing topic", app.SEARCH_CURRENT_COLLECTION)

    assert answer == app.NO_DOCUMENT_ANSWER
    assert sources == []


def test_authentication_boundary_clears_workspace_cached_results():
    app.st.session_state["chat_histories"] = {"private": [{"answer": "old"}]}
    app.st.session_state["last_rag_result"] = {"answer": "old"}
    app.st.session_state["last_summary_result"] = {"answer": "old"}
    app.st.session_state["active_collection"] = "private"

    app.set_authenticated_user("alice", "local")

    assert app.st.session_state.chat_histories == {}
    assert app.st.session_state.last_rag_result is None
    assert app.st.session_state.last_summary_result is None
    assert app.st.session_state.active_collection == app.DEFAULT_COLLECTION


def test_provider_configuration_reports_missing_gemini_key(monkeypatch):
    monkeypatch.setattr(app, "api_key", None)

    error = app.get_provider_configuration_error(app.AI_GEMINI)

    assert "GOOGLE_API_KEY" in error


def test_file_tags_are_normalized_without_case_duplicates():
    assert app.normalize_file_tags("Finance, finance,  legal\nLEGAL") == ["Finance", "legal"]


def test_low_confidence_ocr_requires_review():
    assert app.ocr_requires_review(69.9)
    assert not app.ocr_requires_review(70.0)
    assert not app.ocr_requires_review(None)


def test_summary_templates_include_common_document_workflows():
    assert {"Legal", "Research", "Finance", "Meeting Notes"}.issubset(app.SUMMARY_TEMPLATES)


def test_chat_threads_can_be_created_renamed_and_deleted(monkeypatch, tmp_path):
    monkeypatch.setattr(app, "get_collection_path", lambda name: str(tmp_path / name))
    monkeypatch.setattr(app.durable_storage, "postgres_read_enabled", False)
    monkeypatch.setattr(app.durable_storage, "postgres_enabled", False)
    app.st.session_state["chat_histories"] = {}
    app.st.session_state["active_chat_threads"] = {}

    first = app.get_chat_threads("research")
    created_id = app.create_chat_thread("research", "Legal review")

    assert len(app.get_chat_threads("research")) == 2
    assert app.rename_chat_thread("research", created_id, "Renamed review")
    assert any(item["title"] == "Renamed review" for item in app.get_chat_threads("research"))
    assert app.delete_chat_thread("research", created_id)
    assert len(app.get_chat_threads("research")) == 1


def test_comment_mentions_are_extracted_and_deduplicated():
    assert app.extract_comment_mentions("Please check @alice and @bob; @alice can approve.") == ["alice", "bob"]


def test_local_password_can_be_changed_after_current_password_verification(monkeypatch, tmp_path):
    auth_db = tmp_path / "auth.db"
    monkeypatch.setattr(app, "AUTH_DB", str(auth_db))
    monkeypatch.setattr(app, "USERS_FILE", str(tmp_path / "users.json"))
    app.initialize_auth_database()
    app.register_user("alice", "old-password")
    app.st.session_state["authenticated_user"] = "alice"
    app.st.session_state["auth_source"] = "local"

    success, message = app.change_local_password("old-password", "new-password", "new-password")

    assert success, message
    assert app.verify_password("new-password", app.load_users()["alice"]["password_hash"])


def test_backup_reports_include_verification_status(tmp_path):
    backup_path = tmp_path / "backup.zip"
    with zipfile.ZipFile(backup_path, "w") as archive:
        archive.writestr("documents.json", "[]")

    reports = app.list_backup_reports(str(tmp_path))

    assert reports[0]["valid"] is True
    assert reports[0]["file_name"] == "backup.zip"


def test_connector_manifest_enforces_workspace_and_read_permissions():
    report = sync_connector_manifest({
        "provider": "google_drive",
        "workspace_id": "alice",
        "collection": "drive_docs",
        "items": [
            {"id": "1", "name": "allowed.txt", "text": "hello", "permissions": ["read"]},
            {"id": "2", "name": "blocked.txt", "text": "secret", "permissions": ["write"]},
        ],
    }, "alice")

    assert [item["name"] for item in report["accepted"]] == ["allowed.txt"]
    assert report["rejected"][0]["reason"] == "read permission missing"


def test_chat_history_pdf_export_returns_a_pdf(monkeypatch):
    monkeypatch.setattr(app, "get_chat_history", lambda _: [{
        "question": "What is covered?",
        "answer": "Document extraction is covered.",
        "search_mode": app.SEARCH_CURRENT_COLLECTION,
        "sources": [],
    }])

    pdf_data = app.generate_chat_history_pdf("research")

    assert pdf_data.startswith(b"%PDF")


def test_login_lockout_role_permissions_and_audit_log(monkeypatch, tmp_path):
    auth_db = tmp_path / "auth.db"
    monkeypatch.setattr(app, "AUTH_DB", str(auth_db))
    monkeypatch.setattr(app, "USERS_FILE", str(tmp_path / "users.json"))
    monkeypatch.setattr(app, "LOGIN_MAX_ATTEMPTS", 3)
    monkeypatch.setattr(app, "LOGIN_LOCKOUT_SECONDS", 120)

    app.initialize_auth_database()
    with sqlite3.connect(auth_db) as connection:
        connection.execute(
            "INSERT INTO users(username, password_hash, created_at) VALUES (?, ?, ?)",
            ("alice", app.hash_password("correct-password"), app.utc_now_iso())
        )
        connection.execute(
            "INSERT INTO users(username, password_hash, created_at) VALUES (?, ?, ?)",
            ("bob", app.hash_password("correct-password"), app.utc_now_iso())
        )
        connection.commit()
    app.initialize_auth_database()

    for _ in range(3):
        app.record_login_failure("alice")

    assert app.login_lockout_remaining("alice") > 0
    assert any(event["action"] == "login_failed" for event in app.get_audit_events("alice"))

    app.st.session_state["authenticated_user"] = "alice"
    assert app.get_user_role() == "owner"
    success, message = app.set_user_role("bob", "viewer")
    assert success, message
    assert app.get_user_role("bob") == "viewer"
    assert not app.has_permission("edit", "bob")

    app.record_login_success("alice")
    assert app.login_lockout_remaining("alice") == 0


def test_local_session_expiry(monkeypatch, tmp_path):
    monkeypatch.setattr(app, "AUTH_DB", str(tmp_path / "auth.db"))
    monkeypatch.setattr(app, "USERS_FILE", str(tmp_path / "users.json"))
    monkeypatch.setattr(app, "SESSION_TTL_SECONDS", 1)
    app.st.session_state["authenticated_user"] = "alice"
    app.st.session_state["auth_source"] = "local"
    app.st.session_state["authenticated_at"] = time.time() - 10
    app.st.session_state["last_activity_at"] = time.time() - 10

    assert app.expire_local_session_if_needed()
    assert app.st.session_state["authenticated_user"] is None
    assert "expired" in app.st.session_state["auth_notice"].lower()
