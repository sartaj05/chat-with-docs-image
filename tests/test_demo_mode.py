import app
from chat_with_docs.demo_mode import DEMO_COLLECTION, sample_documents


def test_demo_catalog_contains_safe_searchable_samples():
    samples = sample_documents()
    assert len(samples) >= 3
    assert {item["file_type"] for item in samples} >= {"Markdown", "TXT"}
    assert all(item["text"].strip() for item in samples)


def test_demo_workspace_seeds_documents_without_ai_provider(monkeypatch, tmp_path):
    monkeypatch.setattr(app, "WORKSPACES_DIR", str(tmp_path / "workspaces"))
    monkeypatch.setattr(app, "COLLECTIONS_DIR", str(tmp_path / "collections"))
    monkeypatch.setattr(app, "get_provider_configuration_error", lambda: "missing provider")
    app.st.session_state["authenticated_user"] = "demo-user"
    try:
        success, message = app.seed_demo_workspace()
        assert success
        assert "semantic search" in message
        assert app.get_collection_files(DEMO_COLLECTION)
        assert app.st.session_state.active_collection == DEMO_COLLECTION
    finally:
        app.st.session_state["authenticated_user"] = None
