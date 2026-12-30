from chat_with_docs.metadata_migrations import (
    migrate_file_metadata,
    normalize_saved_search_records,
    normalize_search_filters,
)


def test_saved_search_migration_adds_new_filter_defaults():
    normalized = normalize_search_filters({"tag": "finance"})

    assert normalized["tag"] == "finance"
    assert normalized["date_from"] == ""
    assert normalized["sort_order"] == "Relevance"
    assert normalized["min_ocr_confidence"] == 0.0

    records, changed = normalize_saved_search_records([{"name": "Old", "filters": {"tag": "finance"}}])
    assert changed is True
    assert records[0]["filters"]["connector_source"] == "All sources"


def test_file_metadata_migration_backfills_updated_at_and_source(tmp_path):
    collection = tmp_path / "research"
    collection.mkdir()
    (collection / "documents.json").write_text("[]", encoding="utf-8")

    migrated, count = migrate_file_metadata(
        collection,
        [{"page_content": "hello", "metadata": {"file_name": "notes.txt"}}],
        {},
    )

    assert count == 1
    assert migrated["notes.txt"]["updated_at"]
    assert migrated["notes.txt"]["connector_provider"] == "local"
