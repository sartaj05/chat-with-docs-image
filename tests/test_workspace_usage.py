from datetime import datetime, timezone
import json

from chat_with_docs.workspace_usage import append_model_usage, calculate_local_usage


def test_local_usage_counts_storage_documents_pages_and_monthly_cost(tmp_path):
    collection = tmp_path / "collections" / "research"
    collection.mkdir(parents=True)
    (collection / "documents.json").write_text(
        json.dumps([
            {"page_content": "one", "metadata": {"file_name": "a.txt", "page": 1}},
            {"page_content": "two", "metadata": {"file_name": "a.txt", "page": 1}},
            {"page_content": "three", "metadata": {"file_name": "b.txt", "page": 2}},
        ]),
        encoding="utf-8",
    )
    usage_path = tmp_path / "model_usage.json"
    append_model_usage(
        usage_path,
        {"provider": "Gemini Cloud", "estimated_cost_usd": 0.25},
    )

    usage = calculate_local_usage(
        tmp_path,
        now=datetime.now(timezone.utc),
    )

    assert usage["collections"] == 1
    assert usage["files"] == 2
    assert usage["document_chunks"] == 3
    assert usage["pages"] == 2
    assert usage["gemini_cost_usd_month"] == 0.25
    assert usage["storage_bytes"] > 0
